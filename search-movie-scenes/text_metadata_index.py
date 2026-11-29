from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import ollama


ROOT = Path(__file__).resolve().parent
SHOT_METADATA_DIR = ROOT / "data" / "shot_metadata"
DEFAULT_DB_PATH = ROOT / "data" / "text_metadata_index.sqlite3"
DEFAULT_EMBEDDING_MODEL = "qwen3-embedding:4b"
DEFAULT_BATCH_SIZE = 12

QUERY_INSTRUCTION = (
    "Retrieve movie shots whose visual metadata best matches the requested visual content. "
    "Match visible subjects, clothing, actions, facial expressions, settings, and camera framing. "
    "Recognize reasonable synonyms and paraphrases, but do not assume visual details that are "
    "not stated in the metadata."
)


def _get_embeddings(response: Any) -> list[list[float]]:
    """Support both current Ollama response objects and dict-like responses."""
    embeddings = getattr(response, "embeddings", None)
    if embeddings is None and isinstance(response, dict):
        embeddings = response.get("embeddings")
    if not isinstance(embeddings, list) or not embeddings:
        raise RuntimeError("Ollama returned no embeddings. Check the model and Ollama server.")
    return embeddings


def _normalise_vector(values: Iterable[float]) -> np.ndarray:
    vector = np.asarray(list(values), dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Embedding must be a non-empty one-dimensional vector.")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Embedding has an invalid or zero norm.")
    return vector / norm


def metadata_to_document(record: dict[str, Any]) -> str:
    """Convert one metadata record into a consistent, searchable text document."""
    parts: list[str] = []

    movie_name = str(record.get("movie_name") or "").strip()
    description = str(record.get("visual_description") or "").strip()

    if movie_name:
        parts.append(f"Film: {movie_name}.")
    if description:
        parts.append(f"Visual description: {description}")

    fields = (
        ("Subjects", "subjects"),
        ("Clothing and accessories", "clothing"),
        ("Actions", "actions"),
        ("Facial expressions", "expressions"),
    )
    for label, key in fields:
        values = record.get(key)
        if isinstance(values, list):
            clean_values = [str(value).strip() for value in values if str(value).strip()]
        elif isinstance(values, str) and values.strip():
            clean_values = [values.strip()]
        else:
            clean_values = []
        if clean_values:
            parts.append(f"{label}: {', '.join(clean_values)}.")

    for label, key in (("Setting", "setting"), ("Shot type", "shot_type")):
        value = str(record.get(key) or "").strip()
        if value:
            parts.append(f"{label}: {value}.")

    return "\n".join(parts).strip()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS shot_text_embeddings (
            movie_id TEXT NOT NULL,
            shot_id TEXT NOT NULL,
            movie_name TEXT NOT NULL DEFAULT '',
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            document_text TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            embedding BLOB NOT NULL,
            indexed_at TEXT NOT NULL,
            PRIMARY KEY (movie_id, shot_id, model)
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_shot_text_model ON shot_text_embeddings(model)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_shot_text_movie ON shot_text_embeddings(movie_id, model)"
    )
    return connection


def index_movie_metadata(
    metadata_path: Path,
    *,
    model: str = DEFAULT_EMBEDDING_MODEL,
    db_path: Path = DEFAULT_DB_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Embed/update every useful shot in one movie's sidecar metadata JSON."""
    metadata_path = Path(metadata_path).expanduser().resolve()
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Shot metadata file not found: {metadata_path}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a JSON object keyed by shot_id in {metadata_path}")

    records: list[tuple[str, dict[str, Any], str]] = []
    for key, raw_record in loaded.items():
        if not isinstance(raw_record, dict):
            continue
        shot_id = str(raw_record.get("shot_id") or key).strip()
        movie_id = str(raw_record.get("movie_id") or metadata_path.stem).strip()
        if not shot_id or not movie_id:
            continue
        document = metadata_to_document(raw_record)
        # Do not create meaningless embeddings for blank/incomplete metadata.
        if not document:
            continue
        records.append((shot_id, raw_record, document))

    if not records:
        print(f"No searchable metadata records found in {metadata_path}", file=sys.stderr)
        return 0

    movie_ids = {str(record.get("movie_id") or metadata_path.stem) for _, record, _ in records}
    if len(movie_ids) != 1:
        raise ValueError(
            f"Metadata file {metadata_path} contains multiple movie_ids: {sorted(movie_ids)}"
        )
    movie_id = next(iter(movie_ids))

    print(
        f"\n=== Text metadata indexing: {movie_id} "
        f"({len(records)} searchable shots | model={model}) ==="
    )

    connection = _connect(db_path)
    indexed_at = datetime.now(timezone.utc).isoformat()
    dimension: int | None = None
    inserted = 0

    try:
        # Avoid re-embedding unchanged metadata when a movie is indexed again.
        existing_rows = connection.execute(
            """SELECT shot_id, document_text, metadata_json
               FROM shot_text_embeddings WHERE movie_id=? AND model=?""",
            (movie_id, model),
        ).fetchall()
        existing_documents = {
            str(shot_id): (str(document_text), str(metadata_json))
            for shot_id, document_text, metadata_json in existing_rows
        }
        current_ids = {shot_id for shot_id, _, _ in records}
        pending_records = []
        for shot_id, record, document in records:
            metadata_json = json.dumps(record, ensure_ascii=False)
            previous = existing_documents.get(shot_id)
            if previous != (document, metadata_json):
                pending_records.append((shot_id, record, document))

        print(
            f"  {len(pending_records)} new/changed shots need embeddings; "
            f"{len(records) - len(pending_records)} are already current"
        )

        for offset in range(0, len(pending_records), batch_size):
            batch = pending_records[offset : offset + batch_size]
            batch_documents = [document for _, _, document in batch]
            response = ollama.embed(model=model, input=batch_documents)
            vectors = _get_embeddings(response)
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Ollama returned {len(vectors)} vectors for {len(batch)} documents."
                )

            rows = []
            for (shot_id, record, document), values in zip(batch, vectors):
                vector = _normalise_vector(values)
                if dimension is None:
                    dimension = int(vector.size)
                elif vector.size != dimension:
                    raise RuntimeError(
                        "Embedding dimensions changed within one indexing run: "
                        f"expected {dimension}, got {vector.size}."
                    )

                rows.append(
                    (
                        movie_id,
                        shot_id,
                        str(record.get("movie_name") or ""),
                        model,
                        int(vector.size),
                        document,
                        json.dumps(record, ensure_ascii=False),
                        vector.tobytes(),
                        indexed_at,
                    )
                )

            with connection:
                connection.executemany(
                    """
                    INSERT INTO shot_text_embeddings (
                        movie_id, shot_id, movie_name, model, dimensions,
                        document_text, metadata_json, embedding, indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(movie_id, shot_id, model) DO UPDATE SET
                        movie_name=excluded.movie_name,
                        dimensions=excluded.dimensions,
                        document_text=excluded.document_text,
                        metadata_json=excluded.metadata_json,
                        embedding=excluded.embedding,
                        indexed_at=excluded.indexed_at
                    """,
                    rows,
                )
            inserted += len(rows)
            print(
                f"  Embedded {min(offset + len(batch), len(pending_records))}/"
                f"{len(pending_records)} changed shots"
            )

        # Remove stale rows for this movie/model only after all embeddings succeeded.
        existing_ids = {
            row[0]
            for row in connection.execute(
                "SELECT shot_id FROM shot_text_embeddings WHERE movie_id=? AND model=?",
                (movie_id, model),
            ).fetchall()
        }
        stale_ids = existing_ids - current_ids
        if stale_ids:
            with connection:
                connection.executemany(
                    "DELETE FROM shot_text_embeddings WHERE movie_id=? AND shot_id=? AND model=?",
                    [(movie_id, shot_id, model) for shot_id in stale_ids],
                )
    finally:
        connection.close()

    print(
        f"Text index up to date: {inserted} embeddings created/updated, "
        f"{len(records)} searchable shots present, database={db_path}"
    )
    return inserted


def search_text_metadata(
    query: str,
    *,
    limit: int = 20,
    model: str = DEFAULT_EMBEDDING_MODEL,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return top metadata matches using cosine similarity over stored vectors."""
    query = query.strip() if isinstance(query, str) else ""
    if not query:
        raise ValueError("query must be a non-empty string")
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if not Path(db_path).is_file():
        raise FileNotFoundError(
            f"Text metadata index does not exist: {db_path}. "
            "Index the movie metadata first."
        )

    instructed_query = f"Instruct: {QUERY_INSTRUCTION}\nQuery: {query}"
    response = ollama.embed(model=model, input=instructed_query)
    query_vectors = _get_embeddings(response)
    if len(query_vectors) != 1:
        raise RuntimeError("Ollama did not return exactly one query embedding.")
    query_vector = _normalise_vector(query_vectors[0])

    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT movie_id, shot_id, movie_name, dimensions,
                   document_text, metadata_json, embedding
            FROM shot_text_embeddings
            WHERE model=?
            """,
            (model,),
        ).fetchall()
    finally:
        connection.close()

    if not rows:
        return []

    valid_rows: list[sqlite3.Row] = []
    vectors: list[np.ndarray] = []
    for row in rows:
        dimensions = int(row["dimensions"])
        if dimensions != query_vector.size:
            raise RuntimeError(
                f"Embedding dimension mismatch for model {model!r}: indexed vectors are "
                f"{dimensions}, query vector is {query_vector.size}. Rebuild the text index "
                "with the same Ollama model version/tag."
            )
        vector = np.frombuffer(row["embedding"], dtype=np.float32)
        if vector.size != dimensions:
            raise RuntimeError(f"Corrupt embedding for {row['movie_id']}/{row['shot_id']}")
        valid_rows.append(row)
        vectors.append(vector)

    matrix = np.vstack(vectors)
    scores = matrix @ query_vector
    top_indices = np.argsort(scores)[::-1][:limit]

    results: list[dict[str, Any]] = []
    for index in top_indices:
        row = valid_rows[int(index)]
        metadata = json.loads(row["metadata_json"])
        results.append(
            {
                **metadata,
                "movie_id": row["movie_id"],
                "movie_name": row["movie_name"],
                "shot_id": row["shot_id"],
                "document_text": row["document_text"],
                "text_similarity_score": float(scores[index]),
            }
        )
    return results


def index_all_metadata(
    *,
    model: str = DEFAULT_EMBEDDING_MODEL,
    db_path: Path = DEFAULT_DB_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    files = sorted(SHOT_METADATA_DIR.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No metadata JSON files found in {SHOT_METADATA_DIR}")
    total = 0
    for metadata_path in files:
        total += index_movie_metadata(
            metadata_path, model=model, db_path=db_path, batch_size=batch_size
        )
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the textual shot-metadata embedding index.")
    parser.add_argument("--movie-id", help="Index one movie, e.g. movie_1")
    parser.add_argument("--all", action="store_true", help="Index every metadata JSON file")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    if bool(args.movie_id) == bool(args.all):
        parser.error("Specify exactly one of --movie-id or --all")

    if args.all:
        index_all_metadata(model=args.model, db_path=args.db, batch_size=args.batch_size)
    else:
        path = SHOT_METADATA_DIR / f"{args.movie_id}.json"
        index_movie_metadata(path, model=args.model, db_path=args.db, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
