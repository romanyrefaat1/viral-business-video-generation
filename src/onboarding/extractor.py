import json
import re
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field


class ExtractedPageSummary(BaseModel):
    url: str
    title: str
    meta_description: str
    json_ld_products: list[dict] = Field(default_factory=list)
    clean_text: str


def _extract_json_ld_products(soup: BeautifulSoup) -> list[dict]:
    """Extract structured @type=Product blocks embedded in e-commerce pages."""
    products: list[dict] = []
    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string
        if not raw:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue

        items = data if isinstance(data, list) else [data]
        # Handle @graph wrappers
        expanded: list[dict] = []
        for item in items:
            if isinstance(item, dict) and "@graph" in item and isinstance(item["@graph"], list):
                expanded.extend(g for g in item["@graph"] if isinstance(g, dict))
            elif isinstance(item, dict):
                expanded.append(item)

        for entry in expanded:
            entry_type = entry.get("@type", "")
            is_product = (
                entry_type == "Product"
                or (isinstance(entry_type, list) and "Product" in entry_type)
            )
            if is_product:
                offers = entry.get("offers", {})
                if isinstance(offers, list) and offers:
                    offers = offers[0]
                price = offers.get("price") if isinstance(offers, dict) else None
                currency = offers.get("priceCurrency") if isinstance(offers, dict) else None

                products.append(
                    {
                        "name": entry.get("name"),
                        "description": str(entry.get("description", ""))[:300],
                        "category": entry.get("category"),
                        "material": entry.get("material"),
                        "price": f"{price} {currency}".strip() if price else None,
                    }
                )
    return products


def extract_clean_page(url: str, raw_html: str, max_chars: int = 1800) -> ExtractedPageSummary:
    """Strip layout noise and extract structured product metadata + concise page copy."""
    soup = BeautifulSoup(raw_html, "html.parser")

    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    meta_tag = soup.find("meta", attrs={"name": "description"})
    meta_desc = (
        meta_tag.get("content", "").strip()
        if meta_tag and meta_tag.get("content")
        else ""
    )

    json_ld_products = _extract_json_ld_products(soup)

    # Remove non-content tags
    for tag in soup(["script", "style", "nav", "footer", "header", "svg", "noscript", "iframe"]):
        tag.decompose()

    raw_text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in raw_text.splitlines()]
    non_empty_lines = [line for line in lines if len(line) > 2]
    clean_text = "\n".join(non_empty_lines)[:max_chars]

    return ExtractedPageSummary(
        url=url,
        title=title,
        meta_description=meta_desc,
        json_ld_products=json_ld_products,
        clean_text=clean_text,
    )