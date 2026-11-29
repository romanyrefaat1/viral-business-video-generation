import re
from pathlib import Path
from typing import Literal

from src.config import PROFILES_DIR
from src.models.business import BusinessProfile, OnboardingFormInput
from src.onboarding.discovery import discover_and_fetch_pages
from src.onboarding.extractor import ExtractedPageSummary, extract_clean_page
from src.onboarding.synthesizer import synthesize_business_profile
from src.onboarding.url_guard import extract_root_url, normalize_and_validate_url


def slugify_brand_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "brand-profile"


def build_and_save_business_profile(
    form: OnboardingFormInput,
    output_dir: Path = PROFILES_DIR,
) -> tuple[BusinessProfile, Path]:
    """
    Full Onboarding Pipeline:
    1. Validate URL while preserving exact query string/path
    2. Discover & fetch pages via Sitemap-first (fallback to page-by-page link crawl)
    3. Clean HTML & extract JSON-LD product facts
    4. Synthesize verified BusinessProfile JSON via qwen3:8b
    5. Persist to data/profiles/{brand_slug}.json
    """
    brand_slug = slugify_brand_name(form.brand_name)
    discovery_method: Literal["sitemap", "link_crawl", "form_only"] = "form_only"
    extracted_pages: list[ExtractedPageSummary] = []
    pre_audit_notes: list[str] = []

    if form.website_url:
        try:
            exact_url = normalize_and_validate_url(form.website_url)
            form.website_url = exact_url
            root_url = extract_root_url(exact_url)
            discovery_method, raw_html_map = discover_and_fetch_pages(root_url)
            extracted_pages = [
                extract_clean_page(url, html) for url, html in raw_html_map.items()
            ]
            if not extracted_pages:
                pre_audit_notes.append(
                    f"Website '{exact_url}' was unreachable or blocked; generated profile from form data only."
                )
        except ValueError as exc:
            pre_audit_notes.append(
                f"Website URL skipped ({exc}); generated profile from form data only."
            )

    profile = synthesize_business_profile(
        form=form,
        extracted_pages=extracted_pages,
        brand_slug=brand_slug,
        discovery_method=discovery_method,
    )
    profile.audit_notes = pre_audit_notes + profile.audit_notes

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_path = output_dir / f"{brand_slug}.json"
    saved_path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")

    return profile, saved_path


def load_saved_business_profile(
    brand_slug: str, profiles_dir: Path = PROFILES_DIR
) -> BusinessProfile:
    """Load a previously generated business profile JSON for Phase 2–6 generation."""
    path = profiles_dir / f"{brand_slug}.json"
    return BusinessProfile.model_validate_json(path.read_text(encoding="utf-8"))