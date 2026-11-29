from collections import deque
from typing import Literal
from urllib.parse import urljoin, urlparse, urlunparse
import xml.etree.ElementTree as ET

import httpx
from bs4 import BeautifulSoup

from src.config import CRAWL_MAX_PAGES, CRAWL_TIMEOUT_SECONDS, CRAWL_USER_AGENT

EXCLUDED_PATH_KEYWORDS = (
    "/cart",
    "/checkout",
    "/account",
    "/login",
    "/register",
    "/policies",
    "/privacy",
    "/terms",
    "/refund",
    "/shipping",
    "/search",
    "/wp-admin",
    "/wp-json",
)

IGNORED_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".pdf", ".zip", ".mp4", ".css", ".js"
)


def _normalize_internal_url(base_url: str, href: str) -> str | None:
    """Resolve relative links, enforce same-domain, strip query/fragment, and filter noise."""
    joined = urljoin(base_url, href.strip())
    parsed = urlparse(joined)
    base_parsed = urlparse(base_url)

    if parsed.scheme not in ("http", "https"):
        return None
    if parsed.netloc.lower() != base_parsed.netloc.lower():
        return None

    path = parsed.path or "/"
    lower_path = path.lower()
    if any(lower_path.endswith(ext) for ext in IGNORED_EXTENSIONS):
        return None
    if any(bad in lower_path for bad in EXCLUDED_PATH_KEYWORDS):
        return None

    return urlunparse((parsed.scheme, parsed.netloc.lower(), path, "", "", ""))


def score_url_importance(url: str) -> int:
    """Rank URLs so homepage, brand story, collections, and top products are prioritized."""
    path = urlparse(url).path.lower().rstrip("/")
    if path == "":
        return 100  # Homepage always first
    if any(k in path for k in ("/about", "/our-story", "/story", "/mission", "/who-we-are")):
        return 85
    if any(k in path for k in ("/collections", "/shop", "/catalog", "/store")):
        return 75
    if "/products/" in path or "/product/" in path:
        return 65
    # Penalize deep pagination or blog archives
    if "/blog" in path or "/news" in path:
        return 20
    return 40


def parse_sitemap_xml(xml_text: str) -> tuple[list[str], list[str]]:
    """
    Parse XML sitemap. Returns (page_urls, child_sitemap_urls).
    Handles standard sitemaps and nested <sitemapindex> files.
    """
    page_urls: list[str] = []
    child_sitemaps: list[str] = []

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return page_urls, child_sitemaps

    # Strip XML namespace prefixes for reliable tag matching
    root_tag = root.tag.split("}")[-1].lower()

    if root_tag == "sitemapindex":
        for loc in root.findall(".//{*}loc"):
            if loc.text:
                child_sitemaps.append(loc.text.strip())
    elif root_tag == "urlset":
        for loc in root.findall(".//{*}loc"):
            if loc.text:
                page_urls.append(loc.text.strip())

    return page_urls, child_sitemaps


def _discover_from_sitemaps(
    client: httpx.Client,
    root_url: str,
) -> list[str]:
    """Check robots.txt and standard sitemap paths to extract prioritized page URLs."""
    candidate_sitemaps: list[str] = []

    # 1. Check robots.txt for Sitemap directives
    try:
        robots_res = client.get(urljoin(root_url, "/robots.txt"))
        if robots_res.status_code == 200:
            for line in robots_res.text.splitlines():
                if line.lower().startswith("sitemap:"):
                    sm_url = line.split(":", 1)[1].strip()
                    if sm_url not in candidate_sitemaps:
                        candidate_sitemaps.append(sm_url)
    except httpx.HTTPError:
        pass

    # 2. Add standard fallback sitemap paths
    for default_path in ("/sitemap.xml", "/sitemap_index.xml"):
        sm_url = urljoin(root_url, default_path)
        if sm_url not in candidate_sitemaps:
            candidate_sitemaps.append(sm_url)

    discovered_pages: set[str] = set()
    visited_sitemaps: set[str] = set()
    queue = deque(candidate_sitemaps)

    while queue and len(visited_sitemaps) < 5:
        sm_url = queue.popleft()
        if sm_url in visited_sitemaps:
            continue
        visited_sitemaps.add(sm_url)

        try:
            res = client.get(sm_url)
            if res.status_code != 200 or "<" not in res.text:
                continue
        except httpx.HTTPError:
            continue

        pages, children = parse_sitemap_xml(res.text)
        for p in pages:
            norm = _normalize_internal_url(root_url, p)
            if norm:
                discovered_pages.add(norm)

        # Prioritize product/page/collection sub-sitemaps first
        children.sort(
            key=lambda u: any(k in u.lower() for k in ("product", "collection", "page")),
            reverse=True,
        )
        for child in children[:3]:
            if child not in visited_sitemaps:
                queue.append(child)

    return sorted(discovered_pages, key=score_url_importance, reverse=True)


def _discover_via_link_crawl(
    client: httpx.Client,
    root_url: str,
    max_pages: int = CRAWL_MAX_PAGES,
) -> tuple[list[str], dict[str, str]]:
    """
    Fallback when no sitemap exists: breadth-first page-by-page link traversal up to depth 2.
    Returns (selected_urls, prefetched_html_map).
    """
    visited: set[str] = set()
    prefetched_html: dict[str, str] = {}
    queue: deque[tuple[str, int]] = deque([(root_url, 0)])

    while queue and len(visited) < max_pages:
        current_url, depth = queue.popleft()
        if current_url in visited:
            continue

        try:
            res = client.get(current_url)
            if res.status_code != 200 or "text/html" not in res.headers.get("content-type", ""):
                continue
        except httpx.HTTPError:
            continue

        visited.add(current_url)
        prefetched_html[current_url] = res.text

        if depth >= 2:
            continue

        soup = BeautifulSoup(res.text, "html.parser")
        next_links: set[str] = set()
        for a_tag in soup.find_all("a", href=True):
            norm = _normalize_internal_url(root_url, a_tag["href"])
            if norm and norm not in visited:
                next_links.add(norm)

        for link in sorted(next_links, key=score_url_importance, reverse=True):
            queue.append((link, depth + 1))

    return list(visited), prefetched_html


def discover_and_fetch_pages(
    root_url: str,
    max_pages: int = CRAWL_MAX_PAGES,
) -> tuple[Literal["sitemap", "link_crawl", "form_only"], dict[str, str]]:
    """
    Discover the most important pages via sitemap first, falling back to page-by-page
    link crawling if no sitemap is found. Returns (method_used, {url: raw_html}).
    """
    headers = {"User-Agent": CRAWL_USER_AGENT}
    with httpx.Client(
        headers=headers,
        timeout=CRAWL_TIMEOUT_SECONDS,
        follow_redirects=True,
    ) as client:
        # 1. Sitemap-first discovery
        sitemap_urls = _discover_from_sitemaps(client, root_url)
        # 1. Sitemap-first discovery with balanced page-type selection
        sitemap_urls = _discover_from_sitemaps(client, root_url)
        if sitemap_urls:
            about_urls = [u for u in sitemap_urls if any(k in u.lower() for k in ("/about", "/story", "/mission"))]
            collection_urls = [u for u in sitemap_urls if "/collections/" in u.lower()]
            product_urls = [u for u in sitemap_urls if "/products/" in u.lower() or "/product/" in u.lower()]
            other_urls = [
                u for u in sitemap_urls
                if u not in about_urls and u not in collection_urls and u not in product_urls and u != root_url
            ]

            balanced_urls: list[str] = [root_url]
            for bucket in (about_urls[:1], collection_urls[:2], product_urls[:2], other_urls):
                for u in bucket:
                    if u not in balanced_urls and len(balanced_urls) < max_pages:
                        balanced_urls.append(u)

            html_map: dict[str, str] = {}
            for url in balanced_urls:
                try:
                    res = client.get(url)
                    if res.status_code == 200 and "text/html" in res.headers.get("content-type", ""):
                        html_map[url] = res.text
                except httpx.HTTPError:
                    continue
            if html_map:
                return "sitemap", html_map

        # 2. Page-by-page link traversal fallback
        crawled_urls, html_map = _discover_via_link_crawl(
            client, root_url, max_pages=max_pages
        )
        if crawled_urls and html_map:
            return "link_crawl", html_map

    return "form_only", {}