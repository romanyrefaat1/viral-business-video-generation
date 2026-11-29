import json
import re
from pathlib import Path
from typing import Optional

from src.config import (
    LAYER2_ANALYSIS_PATH,
    LAYER3_INDEX_PATH,
    SOURCE_DOCUMENT_MAP,
)
from src.knowledge.schema import CreativeIndex, CreativeIndexRecord


class KnowledgeLoader:
    def __init__(
        self,
        index_path: Path = LAYER3_INDEX_PATH,
        layer2_path: Path = LAYER2_ANALYSIS_PATH,
        source_map: dict[str, Path] = SOURCE_DOCUMENT_MAP,
    ):
        self.index_path = index_path
        self.layer2_path = layer2_path
        self.source_map = source_map
        self._index: Optional[CreativeIndex] = None
        self._layer2_sections: Optional[dict[str, str]] = None

    def load_format_index(self) -> CreativeIndex:
        """Load and validate Layer 3 JSON index."""
        if self._index is None:
            raw_data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self._index = CreativeIndex.model_validate(raw_data)
        return self._index

    def get_format_by_id(self, format_id: str) -> CreativeIndexRecord:
        """Strictly resolve an LLM-provided format_id against the trusted index."""
        index = self.load_format_index()
        for fmt in index.formats:
            if fmt.format_id == format_id:
                return fmt
        raise KeyError(f"Untrusted or unknown format_id: '{format_id}'")

    def _parse_layer2_anchors(self) -> dict[str, str]:
        """Split Layer 2 markdown into blocks keyed by <a id="..."></a> anchors."""
        if self._layer2_sections is not None:
            return self._layer2_sections

        content = self.layer2_path.read_text(encoding="utf-8")
        anchor_pattern = re.compile(r'<a\s+id="([^"]+)"\s*></a>')
        matches = list(anchor_pattern.finditer(content))

        sections: dict[str, str] = {}
        for i, match in enumerate(matches):
            anchor_id = match.group(1)
            start_pos = match.end()
            # Stop at next anchor or top-level section (e.g., ## 3. Notes)
            if i + 1 < len(matches):
                end_pos = matches[i + 1].start()
            else:
                next_h2 = re.search(r"\n##\s+", content[start_pos:])
                end_pos = start_pos + next_h2.start() if next_h2 else len(content)

            sections[anchor_id] = content[start_pos:end_pos].strip()

        self._layer2_sections = sections
        return sections

    def get_deep_analysis(self, format_id: str) -> list[dict[str, str]]:
        """Retrieve all Layer 2 deep analysis records linked to a format_id."""
        fmt = self.get_format_by_id(format_id)
        sections = self._parse_layer2_anchors()

        results = []
        for ref in fmt.deep_analysis_refs:
            if ref.anchor not in sections:
                raise KeyError(
                    f"Broken Layer 2 anchor '{ref.anchor}' for format '{format_id}'"
                )
            results.append(
                {
                    "post_id": ref.post_id,
                    "anchor": ref.anchor,
                    "content": sections[ref.anchor],
                }
            )
        return results

    def get_source_post(self, post_id: str) -> str:
        """Retrieve the full raw research section for a post_id from Layer 1."""
        index = self.load_format_index()
        target_ref = None
        for fmt in index.formats:
            if post_id in fmt.source_post_ids:
                target_ref = fmt.source_refs[0]
                break

        if not target_ref:
            raise KeyError(f"No source reference found for post_id '{post_id}'")

        file_path = self.source_map.get(target_ref.document_id)
        if not file_path or not file_path.exists():
            raise FileNotFoundError(
                f"Layer 1 file missing for {target_ref.document_id}: {file_path}"
            )

        lines = file_path.read_text(encoding="utf-8").splitlines()

        # Prefer line range when available, bounded safely
        if target_ref.line_start and target_ref.line_end:
            start_idx = max(0, target_ref.line_start - 1)
            end_idx = min(len(lines), target_ref.line_end)
            return "\n".join(lines[start_idx:end_idx]).strip()

        raise ValueError(f"Missing line bounds for post_id '{post_id}'")

    def get_source_section(self, post_id: str, section_heading: str) -> str:
        """Extract a specific markdown subsection (e.g. 'Dialogue' or 'Comments') from Layer 1."""
        post_text = self.get_source_post(post_id)
        pattern = re.compile(
            rf"(^#+\s+.*{re.escape(section_heading)}.*$)",
            re.IGNORECASE | re.MULTILINE,
        )
        match = pattern.search(post_text)
        if not match:
            return f"[Section '{section_heading}' not found in {post_id}]"

        start = match.start()
        # Capture until the next heading of equal or higher level
        heading_level = len(match.group(1).split()[0])
        next_heading = re.search(
            rf"\n#{{1,{heading_level}}}\s+", post_text[match.end() :]
        )
        end = match.end() + next_heading.start() if next_heading else len(post_text)
        return post_text[start:end].strip()