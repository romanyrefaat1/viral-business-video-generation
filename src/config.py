from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge-base"

LAYER3_INDEX_PATH = KNOWLEDGE_DIR / "layer3_formats_index.mock.json"
LAYER2_ANALYSIS_PATH = KNOWLEDGE_DIR / "layer2_deep_analysis.mock.md"

# Maps document_id in JSON to actual files on disk
SOURCE_DOCUMENT_MAP: dict[str, Path] = {
    "SRC-A": KNOWLEDGE_DIR / "layer1_raw_research.md",
    "SRC-B": KNOWLEDGE_DIR / "gemini-code-1795891715229.md",
}

# model
OLLAMA_MODEL = "qwen3:8b"

# business info
PROFILES_DIR = BASE_DIR / "data" / "profiles"
CRAWL_MAX_PAGES = 6
CRAWL_TIMEOUT_SECONDS = 8.0
CRAWL_USER_AGENT = "ViralVideoCreativeEngineBot/0.1 (+brand-onboarding)"

# video generation
OUTPUTS_DIR = BASE_DIR / "outputs"
SEARCH_SCENES_SCRIPT = BASE_DIR / "search-movie-scenes" / "search_shots.py"