from src.knowledge.loader import KnowledgeLoader


def audit_knowledge_base(loader: KnowledgeLoader) -> list[str]:
    """
    Verify that every format in Layer 3 resolves cleanly to `reusable_format_recipes`,
    `taxonomy_codebook`, Layer 2 (`deep_analysis_refs`), and Layer 1 (`source_refs`).
    """
    errors: list[str] = []
    index = loader.load_format_index()
    cb = index.taxonomy_codebook or {}

    valid_recipes = {r.recipe_id for r in index.reusable_format_recipes}
    valid_topics = set(cb.get("topics", {}).keys())
    valid_frames = set(cb.get("social_frames", {}).keys())
    valid_fc = set(cb.get("format_classes", {}).keys())
    valid_mechs = set(cb.get("mechanisms", {}).keys())
    valid_emotions = set(cb.get("emotions", {}).keys())
    valid_roles = set(cb.get("marketing_roles", {}).keys())
    valid_audiences = set(cb.get("audience_segments", {}).keys())
    valid_hooks = set(cb.get("hook_principles", {}).keys())
    valid_retention = set(cb.get("retention_principles", {}).keys())
    valid_visual = set(cb.get("visual_principles", {}).keys())
    valid_narrative = set(cb.get("narrative_patterns", {}).keys())
    valid_text = set(cb.get("text_patterns", {}).keys())
    valid_audio = set(cb.get("audio_principles", {}).keys())
    valid_pi = set(cb.get("product_integration_modes", {}).keys())
    valid_safety = set(cb.get("safety_rules", {}).keys())
    valid_dq = set(cb.get("data_quality_issues", {}).keys())

    # 1. Verify every recipe references valid codebook IDs
    for recipe in index.reusable_format_recipes:
        for tid in recipe.topic_ids:
            if valid_topics and tid not in valid_topics:
                errors.append(f"Recipe {recipe.recipe_id}: Unknown topic_id '{tid}'.")
        for mid in recipe.mechanism_ids:
            if valid_mechs and mid not in valid_mechs:
                errors.append(f"Recipe {recipe.recipe_id}: Unknown mechanism_id '{mid}'.")
        for aid in recipe.audience_ids:
            if valid_audiences and aid not in valid_audiences:
                errors.append(f"Recipe {recipe.recipe_id}: Unknown audience_id '{aid}'.")

    # 2. Verify every format in Layer 3 resolves cleanly
    for fmt in index.formats:
        if valid_recipes and fmt.recipe_id not in valid_recipes:
            errors.append(f"{fmt.format_id}: Unknown recipe_id '{fmt.recipe_id}'.")

        c = fmt.classification
        for code_list, valid_set, label in [
            (c.topic_ids, valid_topics, "topic_id"),
            (c.social_frame_ids, valid_frames, "social_frame_id"),
            (c.format_family_ids, valid_fc, "format_family_id"),
            (c.emotion_ids, valid_emotions, "emotion_id"),
            (c.marketing_role_ids, valid_roles, "marketing_role_id"),
            (c.audience_ids, valid_audiences, "audience_id"),
            (c.hook_principle_ids, valid_hooks, "hook_principle_id"),
            (c.retention_principle_ids, valid_retention, "retention_principle_id"),
            (c.visual_principle_ids, valid_visual, "visual_principle_id"),
            (c.narrative_pattern_ids, valid_narrative, "narrative_pattern_id"),
            (c.text_pattern_ids, valid_text, "text_pattern_id"),
            (c.audio_principle_ids, valid_audio, "audio_principle_id"),
            (fmt.rights_and_constraints.safety_rules, valid_safety, "safety_rule"),
            (fmt.evidence_quality.dq_flags, valid_dq, "dq_flag"),
        ]:
            if valid_set:
                for item in code_list:
                    if item not in valid_set:
                        errors.append(f"{fmt.format_id}: Unknown {label} '{item}'.")

        if valid_mechs:
            for m in c.mechanisms:
                if m.id not in valid_mechs:
                    errors.append(f"{fmt.format_id}: Unknown mechanism '{m.id}'.")

        if valid_pi and c.product_integration_mode and c.product_integration_mode not in valid_pi:
            errors.append(
                f"{fmt.format_id}: Unknown product_integration_mode '{c.product_integration_mode}'."
            )

        # Commercial safety defaults (SF08 / SF09)
        if fmt.rights_and_constraints.reuse_original_footage:
            errors.append(f"{fmt.format_id}: reuse_original_footage must be False (SF08).")
        if fmt.rights_and_constraints.reuse_original_audio:
            errors.append(f"{fmt.format_id}: reuse_original_audio must be False (SF09).")

        # Verify Layer 2 anchors resolve
        try:
            analyses = loader.get_deep_analysis(fmt.format_id)
            if not analyses:
                errors.append(f"{fmt.format_id}: Empty deep analysis list.")
        except Exception as e:
            errors.append(f"{fmt.format_id} (Layer 2): {e}")

        # Verify Layer 1 source posts resolve and are non-empty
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