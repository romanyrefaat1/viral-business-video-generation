SHOT TEXT METADATA SEARCH INTEGRATION

WHAT THIS PACKAGE ADDS

1. text_metadata_index.py
   Builds a persistent SQLite vector index from data/shot_metadata/<movie_id>.json.
   It uses Ollama's embedding API and stores normalized float32 vectors.

2. search_shots.py
   Keeps SentrySearch as the visual retrieval channel, adds text metadata retrieval,
   and exposes search_shots() as the hybrid agent-facing function. It combines the
   two ranked lists with Reciprocal Rank Fusion (RRF). Raw scores from the two models
   are never compared directly.

3. build_shot_index.py
   Updated movie ingestion flow. After VLM enrichment, it automatically indexes that
   movie's metadata into the text index. Existing --skip-enrich works only when the
   metadata sidecar already exists; if it does, the sidecar is still text-indexed.

INSTALL / SETUP

From the same backend/search-movie-scenes directory that contains enrich_shots.py:

    ollama pull qwen3-embedding:4b
    pip install numpy ollama

Put these three Python files beside enrich_shots.py, and replace the current
build_shot_index.py and search module with these versions. The updated search module
is named search_shots.py here; if your existing module has another filename, either
rename this file to that filename or copy its contents into the existing module.

RUN A NEW MOVIE

    python build_shot_index.py /path/to/movie.mp4 --movie-id movie_2 --movie-name "Movie Name"

Optional model overrides:

    --vision-model qwen2.5vl:7b
    --embedding-model qwen3-embedding:4b
    --embedding-batch-size 12

If the VLM metadata JSON already exists and you do not want to re-enrich:

    python build_shot_index.py /path/to/movie.mp4 --movie-id movie_2 --skip-enrich

This still creates/updates the text index if data/shot_metadata/movie_2.json exists.

BACKFILL EXISTING MOVIES

After installing the files, you can build the text index for existing metadata sidecars:

    python text_metadata_index.py --all

Or index one movie:

    python text_metadata_index.py --movie-id movie_1

SEARCH

Agent-facing import (hybrid by default):

    from search_shots import search_shots
    results = search_shots("woman wearing a tailored business suit", limit=10)

The results retain the manifest fields and include the VLM metadata fields, plus:
    visual_similarity_score
    text_similarity_score
    rrf_score
    retrieval_sources  # e.g. ["visual", "text"]
    document_text

CLI examples:

    python search_shots.py "woman wearing a tailored business suit" --mode hybrid --limit 10
    python search_shots.py "woman wearing a tailored business suit" --mode text --limit 10
    python search_shots.py "woman wearing a tailored business suit" --mode visual --limit 10

IMPORTANT NOTES

- The SQLite database is data/text_metadata_index.sqlite3. Back it up with your other
  generated indexes; it is not committed to this package.
- The index is model-specific. Search must use the same --embedding-model/model tag used
  to index. If you switch embedding models, index with the new model; each model's rows
  can coexist in the same SQLite database.
- Qwen3 query embeddings use a task instruction. Document embeddings intentionally do
  not, following the model's recommended retrieval format.
- A text match does not prove a visual requirement. Keep your compatibility verifier:
  metadata may say "brown blazer" without proving a complete matching suit.
- This code reads the metadata sidecar format shown in your example: a JSON object keyed
  by shot_id, with fields visual_description, subjects, clothing, actions, expressions,
  setting, and shot_type.
