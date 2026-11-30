import re
from pathlib import Path
from typing import Any, Optional
from src.knowledge.schema import CreativeIndex, CreativeIndexRecord, ReusableFormatRecipe

DEFAULT_KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge"
DEFAULT_LAYER3_PATH = DEFAULT_KNOWLEDGE_DIR / "layer3_formats_index.mock.json"


def _slugify_heading(heading_text: str) -> str:
    """Convert a markdown heading string into a GitHub/Markdown anchor slug."""
    cleaned = re.sub(r"^#+\s*", "", heading_text).strip().lower()
    cleaned = re.sub(r"\{#[^}]+\}", "", cleaned).strip()
    cleaned = re.sub(r"[^\w\s-]", "", cleaned)
    cleaned = re.sub(r"[\s_]+", "-", cleaned)
    return re.sub(r"-+", "-", cleaned).strip("-")


class KnowledgeLoader:
    """
    Lazy, anchor- and line-range-based loader across the 3-layer knowledge base:
      - Layer 3: CreativeIndex JSON (`layer3_formats_index.mock.json`)
      - Layer 2: Deep analysis markdown (`layer2_deep_analysis.mock.md` / `tiktok_creative_intelligence.md`)
      - Layer 1: Raw source documents SRC-A / SRC-B (sliced via `source_refs` line ranges)
    """

    def __init__(
        self,
        layer3_path: Optional[Path] = None,
        base_dir: Optional[Path] = None,
    ):
        if layer3_path is None:
            if DEFAULT_LAYER3_PATH.exists():
                layer3_path = DEFAULT_LAYER3_PATH
            else:
                backend_root = Path(__file__).resolve().parents[2]
                matches = sorted(backend_root.rglob("layer3_formats_index*.json"))
                layer3_path = matches[0] if matches else DEFAULT_LAYER3_PATH

        self.layer3_path = Path(layer3_path)
        self.base_dir = Path(base_dir) if base_dir else self.layer3_path.parent
        self._index_cache: Optional[CreativeIndex] = None
        self._file_cache: dict[str, str] = {}

    def _resolve_path(self, file_name: str) -> Path:
        p = Path(file_name)
        if p.is_absolute() and p.exists():
            return p
        for candidate in (
            self.base_dir / file_name,
            self.base_dir.parent / file_name,
            self.layer3_path.parent / file_name,
        ):
            if candidate.exists():
                return candidate
        return p

    def _read_text(self, file_name: str) -> str:
        if file_name not in self._file_cache:
            path = self._resolve_path(file_name)
            self._file_cache[file_name] = path.read_text(encoding="utf-8")
        return self._file_cache[file_name]

    def load_format_index(self) -> CreativeIndex:
        if self._index_cache is None:
            raw_json = self.layer3_path.read_text(encoding="utf-8")
            self._index_cache = CreativeIndex.model_validate_json(raw_json)
        return self._index_cache

    def get_format_by_id(self, format_id: str) -> CreativeIndexRecord:
        index = self.load_format_index()
        for fmt in index.formats:
            if fmt.format_id == format_id:
                return fmt
        raise KeyError(f"Format ID '{format_id}' not found in Layer 3 index.")

    def get_recipe_by_id(self, recipe_id: str) -> Optional[ReusableFormatRecipe]:
        index = self.load_format_index()
        for recipe in index.reusable_format_recipes:
            if recipe.recipe_id == recipe_id:
                return recipe
        return None

    def _slice_markdown_section(
        self,
        text: str,
        anchor: str,
        section_hint: Optional[str] = None,
    ) -> Optional[str]:
        """
        Locate a Layer 2 markdown section by:
          1. Explicit `{#anchor}` tag
          2. Exact heading match (`anchor` or `section_hint`)
          3. Heading whose slugified title matches `anchor` (e.g. `p01-couple-...`)
          4. Heading starting with `### P01` / `### FR01` extracted from `section_hint` (`§5 P01`)
        """
        lines = text.splitlines(keepends=True)
        offsets: list[int] = []
        pos = 0
        for line in lines:
            offsets.append(pos)
            pos += len(line)

        target_slug = anchor.lstrip("#").strip().lower()
        code_token: Optional[str] = None
        if section_hint:
            m = re.search(r"\b(P\d{2}|FR\d{2}|M\d{2})\b", section_hint)
            if m:
                code_token = m.group(1)
        if not code_token:
            m = re.match(r"^(p\d{2}|fr\d{2}|m\d{2})\b", target_slug)
            if m:
                code_token = m.group(1).upper()

        start_line_idx: Optional[int] = None
        heading_level = 3

        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped.startswith("#"):
                continue
            hashes = len(stripped) - len(stripped.lstrip("#"))
            if hashes == 0 or (len(stripped) > hashes and stripped[hashes] != " "):
                continue

            if f"{{#{target_slug}}}" in stripped.lower():
                start_line_idx = idx
                heading_level = hashes
                break
            if stripped == anchor or (section_hint and section_hint in stripped):
                start_line_idx = idx
                heading_level = hashes
                break
            if _slugify_heading(stripped) == target_slug:
                start_line_idx = idx
                heading_level = hashes
                break
            if code_token and re.match(
                rf"^#+\s*(?:§\d+\s+)?{re.escape(code_token)}(?:[\s:—–-]|$)",
                stripped,
            ):
                start_line_idx = idx
                heading_level = hashes
                break

        if start_line_idx is None:
            return None

        start_offset = offsets[start_line_idx]
        end_offset = len(text)
        for next_idx in range(start_line_idx + 1, len(lines)):
            stripped = lines[next_idx].strip()
            if stripped.startswith("#"):
                hashes = len(stripped) - len(stripped.lstrip("#"))
                if 0 < hashes <= heading_level and (
                    len(stripped) > hashes and stripped[hashes] == " "
                ):
                    end_offset = offsets[next_idx]
                    break

        return text[start_offset:end_offset].strip()

    def get_deep_analysis(self, format_id: str) -> list[dict[str, str]]:
        """
        Slice ONLY the Layer 2 sections referenced by `fmt.deep_analysis_refs`
        (plus its matching `recipe_id` section `FR01–FR12` if present in Layer 2).
        """
        fmt = self.get_format_by_id(format_id)
        results: list[dict[str, str]] = []

        for ref in fmt.deep_analysis_refs:
            text = self._read_text(ref.file_name)
            sliced = self._slice_markdown_section(text, ref.anchor, ref.section)
            if sliced is None:
                raise ValueError(
                    f"Anchor '{ref.anchor}' (section '{ref.section}') not found in "
                    f"'{ref.file_name}' for {format_id}"
                )
            results.append(
                {
                    "post_id": ref.post_id,
                    "section": ref.section or "",
                    "anchor": ref.anchor,
                    "content": sliced,
                }
            )

        if fmt.recipe_id and fmt.deep_analysis_refs:
            l2_file = fmt.deep_analysis_refs[0].file_name
            text = self._read_text(l2_file)
            recipe_slice = self._slice_markdown_section(
                text, fmt.recipe_id.lower(), f"§12 {fmt.recipe_id}"
            )
            if recipe_slice:
                results.append(
                    {
                        "post_id": fmt.recipe_id,
                        "section": f"§12 {fmt.recipe_id}",
                        "anchor": fmt.recipe_id.lower(),
                        "content": recipe_slice,
                    }
                )

        return results

    def get_source_post(self, post_id: str) -> str:
        """
        Slice ONLY the Layer 1 source lines referenced for `post_id` via `source_refs`.
        """
        index = self.load_format_index()
        matching_refs = []
        for fmt in index.formats:
            if post_id in fmt.source_post_ids:
                idx = fmt.source_post_ids.index(post_id)
                if idx < len(fmt.source_refs):
                    matching_refs.append(fmt.source_refs[idx])
                else:
                    matching_refs.extend(fmt.source_refs)
                break

        if not matching_refs:
            raise KeyError(f"Post ID '{post_id}' not found in any format's source_post_ids.")

        chunks: list[str] = []
        for ref in matching_refs:
            text = self._read_text(ref.file_name)
            lines = text.splitlines()
            if ref.line_start is not None and ref.line_end is not None:
                start = max(0, ref.line_start - 1)
                end = min(len(lines), ref.line_end)
                chunks.append("\n".join(lines[start:end]).strip())
            else:
                chunks.append(text.strip())

        return "\n\n".join(c for c in chunks if c)

    def get_source_section(self, post_id: str, section_heading: str) -> str:
        """
        Slice a specific sub-heading within `post_id`'s Layer 1 slice.
        """
        post_text = self.get_source_post(post_id)
        start_idx = post_text.find(section_heading)
        if start_idx == -1:
            return ""
        next_heading = post_text.find("\n#", start_idx + len(section_heading))
        if next_heading == -1:
            return post_text[start_idx:].strip()
        return post_text[start_idx:next_heading].strip()

    def get_resolved_taxonomy_contract(self) -> dict[str, Any]:
        """
        Combine `taxonomy_contract`, `taxonomy_codebook`, and `originality_and_operating_rules`
        so LLM 2 receives full, non-opaque ID definitions directly from Layer 3.
        """
        index = self.load_format_index()
        return {
            **index.taxonomy_contract,
            "codebook": index.taxonomy_codebook,
            "operating_rules": index.originality_and_operating_rules,
        }