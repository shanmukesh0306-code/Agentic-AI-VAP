"""Query the ./chroma_db/ knowledge base with grounded citations and out-of-domain refusal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import chromadb

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DB_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "ece_knowledge"
DEFAULT_MAX_DISTANCE = 1.35


def query_rag(
    question: str,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 3,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> dict:
    """
    Query ChromaDB for `question` and return a grounded answer citing source files.
    Refuses cleanly when the question is empty, the DB is empty, or similarity is poor.
    """
    clean_q = (question or "").strip()
    if not clean_q:
        return {
            "question": question,
            "grounded": False,
            "refused": True,
            "answer": "I cannot answer an empty question. Please ask about topics in knowledge_base/.",
            "sources": [],
            "matches": [],
        }

    if not db_dir.exists():
        return {
            "question": clean_q,
            "grounded": False,
            "refused": True,
            "answer": "I cannot answer because the knowledge base index is missing. Run ingest.py first.",
            "sources": [],
            "matches": [],
        }

    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)
    total = collection.count()
    if total == 0:
        return {
            "question": clean_q,
            "grounded": False,
            "refused": True,
            "answer": "I cannot answer because the knowledge base collection is empty. Run ingest.py first.",
            "sources": [],
            "matches": [],
        }

    res = collection.query(
        query_texts=[clean_q],
        n_results=min(max(1, top_k), total),
        include=["documents", "metadatas", "distances"],
    )

    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    matches: list[dict] = []
    best_distance = min((float(d) for d in dists), default=float("inf"))

    for doc, meta, dist in zip(docs, metas, dists):
        score_dist = float(dist)
        if score_dist <= max_distance:
            source = str((meta or {}).get("source", "unknown"))
            matches.append(
                {
                    "source": source,
                    "distance": round(score_dist, 4),
                    "text": str(doc),
                }
            )

    if not matches:
        return {
            "question": clean_q,
            "grounded": False,
            "refused": True,
            "answer": (
                f"I cannot answer this from the knowledge base because no sufficiently relevant "
                f"context was found (closest distance {best_distance:.3f} > threshold {max_distance:.2f})."
            ),
            "sources": [],
            "matches": [],
        }

    sources: list[str] = []
    for m in matches:
        if m["source"] not in sources:
            sources.append(m["source"])

    lines = ["Based on the indexed knowledge base:"]
    for m in matches:
        lines.append(f"- [{m['source']}] (distance={m['distance']}): {m['text']}")
    lines.append(f"\nSources: {', '.join(sources)}")

    return {
        "question": clean_q,
        "grounded": True,
        "refused": False,
        "answer": "\n".join(lines),
        "sources": sources,
        "matches": matches,
    }


def ask(
    question: str,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 3,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> dict:
    """Alias for `query_rag` supporting `ask(question)` callers."""
    return query_rag(
        question=question,
        db_dir=db_dir,
        collection_name=collection_name,
        top_k=top_k,
        max_distance=max_distance,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the ./chroma_db/ RAG knowledge base.")
    parser.add_argument("question", type=str, help="Question to answer from ./knowledge_base/.")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE)
    parser.add_argument("--json", action="store_true", help="Print full JSON result.")
    args = parser.parse_args()

    result = query_rag(
        args.question,
        db_dir=args.db_dir,
        top_k=args.top_k,
        max_distance=args.max_distance,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["answer"])


if __name__ == "__main__":
    main()
