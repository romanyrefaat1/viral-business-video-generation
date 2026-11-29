from src.knowledge.loader import KnowledgeLoader


def audit_knowledge_base(loader: KnowledgeLoader) -> list[str]:
    """Verify that every format in Layer 3 resolves cleanly to Layer 2 and Layer 1."""
    errors: list[str] = []
    index = loader.load_format_index()

    for fmt in index.formats:
        # 1. Verify Layer 2 anchors exist
        try:
            analyses = loader.get_deep_analysis(fmt.format_id)
            if not analyses:
                errors.append(f"{fmt.format_id}: Empty deep analysis list.")
        except Exception as e:
            errors.append(f"{fmt.format_id} (Layer 2): {e}")

        # 2. Verify Layer 1 source posts exist and are non-empty
        for post_id in fmt.source_post_ids:
            try:
                raw_text = loader.get_source_post(post_id)
                if len(raw_text) < 50:
                    errors.append(
                        f"{fmt.format_id} / {post_id}: Layer 1 slice suspiciously short."
                    )
            except Exception as e:
                errors.append(f"{fmt.format_id} / {post_id} (Layer 1): {e}")

    return errors