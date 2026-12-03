"""Pytest suite for Day 2 RAG pipeline: ingest idempotency, retrieval, and refusal."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import chromadb

from ingest import COLLECTION_NAME, DEFAULT_KB_DIR, ingest_directory
from query import ask, query_rag


def test_ingest_is_idempotent_and_skips_empty_markdown(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    first_count = ingest_directory(kb_dir=DEFAULT_KB_DIR, db_dir=db_dir)
    assert first_count > 0

    second_count = ingest_directory(kb_dir=DEFAULT_KB_DIR, db_dir=db_dir)
    assert second_count == first_count

    col = chromadb.PersistentClient(path=str(db_dir)).get_collection(COLLECTION_NAME)
    stored = col.get(include=["metadatas"])
    sources = {m["source"] for m in stored["metadatas"]}
    assert "hardware_hackathon.md" in sources
    assert "software_hackathon.md" in sources
    assert "Hackathons in bangalore.md" not in sources


def test_in_domain_retrieval_cites_sources(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    ingest_directory(kb_dir=DEFAULT_KB_DIR, db_dir=db_dir)

    hw = query_rag(
        "Which hardware hackathons in Bengaluru feature Vidyutspanda or CircuitX?",
        db_dir=db_dir,
    )
    assert hw["grounded"] is True
    assert hw["refused"] is False
    assert any(
        s in hw["sources"]
        for s in ("vidyutspanda_dsu_bengaluru.md", "circuitx_bmsitm_bengaluru.md", "hardware_hackathon.md")
    )
    assert hw["sources"][0] in hw["answer"]

    sw = ask(
        "Tell me about The DevForge hackathon at Scaler School of Technology in Bengaluru",
        db_dir=db_dir,
    )
    assert sw["grounded"] is True
    assert sw["refused"] is False
    assert any(
        s in sw["sources"]
        for s in ("the_devforge_scaler_bengaluru.md", "software_hackathon.md")
    )


def test_out_of_domain_questions_refuse_without_hallucinating(tmp_path: Path):
    db_dir = tmp_path / "chroma_db"
    ingest_directory(kb_dir=DEFAULT_KB_DIR, db_dir=db_dir)

    for bad_q in (
        "What is the recipe for chocolate lava cake?",
        "Who won the 1998 FIFA World Cup?",
        "   ",
    ):
        res = query_rag(bad_q, db_dir=db_dir)
        assert res["grounded"] is False
        assert res["refused"] is True
        assert res["sources"] == []
        assert "cannot answer" in res["answer"].lower()


def test_query_cli_execution(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent
    db_dir = tmp_path / "chroma_db"
    ingest_directory(kb_dir=DEFAULT_KB_DIR, db_dir=db_dir)

    ok_proc = subprocess.run(
        [
            sys.executable,
            "query.py",
            "Which hardware hackathons happen in Bengaluru like Vidyutspanda?",
            "--db-dir",
            str(db_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "vidyutspanda" in ok_proc.stdout.lower() or "hardware_hackathon.md" in ok_proc.stdout.lower()

    refuse_proc = subprocess.run(
        [
            sys.executable,
            "query.py",
            "What is the recipe for chocolate lava cake?",
            "--db-dir",
            str(db_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "cannot answer" in refuse_proc.stdout.lower()
