"""Capstone 3 (Research): Sandboxed paper benchmark, Pareto, and hardware budget tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb


def _resolve_safe(workdir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `workdir`, rejecting traversal escapes."""
    if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
        raise ValueError("Invalid relative path.")
    root = workdir.resolve()
    target = (root / rel_path).resolve()
    if root not in target.parents and target != root:
        raise PermissionError(f"Path '{rel_path}' escapes workspace.")
    return target


def _parse_finite_number(value: object) -> float | None:
    """Return finite float for valid int/float inputs; reject bool, None, NaN, Inf, and strings."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _partition_records(
    raw: list,
    required_fields: tuple[str, ...],
) -> tuple[list[dict], list[dict]]:
    """Split raw JSON paper rows into validated records and quarantined entries."""
    valid: list[dict] = []
    quarantined: list[dict] = []

    for idx, row in enumerate(raw):
        if not isinstance(row, dict) or not isinstance(row.get("paper_id"), str) or not row["paper_id"].strip():
            quarantined.append({"index": idx, "reason": "malformed_row"})
            continue

        bad_field = None
        for field in required_fields:
            parsed = _parse_finite_number(row.get(field))
            if parsed is None:
                bad_field = field
                break
            if field in {"latency_ms", "sram_kb", "power_mw"} and parsed < 0:
                bad_field = field
                break
            if field == "f1_score" and not (0.0 <= parsed <= 1.0):
                bad_field = field
                break

        if bad_field is not None:
            quarantined.append(
                {
                    "index": idx,
                    "paper_id": row.get("paper_id"),
                    "reason": f"NaN_or_non_numeric:{bad_field}",
                }
            )
            continue

        valid.append(row)

    return valid, quarantined


def _load_records(
    workdir: Path,
    filepath: str,
    records: list[dict] | None,
    required_fields: tuple[str, ...],
) -> tuple[dict | None, list[dict], list[dict]]:
    """Load and validate paper records either from inline list or sandboxed JSON file."""
    if records is not None:
        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected list of paper records."}, [], []
        valid, quarantined = _partition_records(records, required_fields)
        return None, valid, quarantined

    try:
        target = _resolve_safe(workdir, filepath)
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}, [], []

    if not target.is_file():
        data_dir = workdir / "data"
        hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
        return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}, [], []

    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": "JSONDecodeError", "detail": str(exc)}, [], []
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}, [], []

    if not isinstance(raw, list):
        return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}, [], []

    valid, quarantined = _partition_records(raw, required_fields)
    return None, valid, quarantined


def list_dir(workdir: Path, directory: str = ".") -> dict:
    """List directory entries strictly inside `workdir`."""
    try:
        target = _resolve_safe(workdir, directory)
        if not target.is_dir():
            hints = sorted(p.name + "/" for p in workdir.iterdir() if p.is_dir()) if workdir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'.", "hints": hints}
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict:
    """Read and validate paper abstract JSON, quarantining NaN/null/non-numeric metrics."""
    err, valid, quarantined = _load_records(workdir, filepath, None, ("latency_ms", "f1_score"))
    if err is not None:
        return err
    return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}


def query_standards(workdir: Path, query_text: str) -> dict:
    """Query the local ChromaDB `research_specs` collection safely."""
    try:
        if not isinstance(query_text, str):
            return {"ok": False, "error": "TypeError", "detail": "query_text must be a string."}
        if not query_text.strip():
            return {"ok": True, "hits": []}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(
            query_texts=[query_text],
            n_results=min(4, col.count()),
            include=["documents", "metadatas", "distances"],
        )
        return {
            "ok": True,
            "hits": [
                {
                    "source": meta.get("source", "unknown"),
                    "text": doc,
                    "distance": round(float(dist), 4),
                }
                for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
            ],
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _format_research_report(
    workdir: Path,
    content: str,
    records: list[dict] | None = None,
    quarantined: list[dict] | None = None,
) -> str:
    """Append Markdown table of qualified papers and quarantined reasons to research_report.md."""
    if records is None and quarantined is None:
        paper_res = read_papers(workdir, "data/paper_abstracts.json")
        if paper_res.get("ok"):
            records = paper_res.get("records", [])
            quarantined = paper_res.get("quarantined", [])

    if records is None and quarantined is None:
        return content

    records = records or []
    quarantined = quarantined or []
    if "| paper_id |" in content and "## Quarantined Papers" in content:
        return content

    qualified = sorted(
        (
            r
            for r in records
            if (_parse_finite_number(r.get("latency_ms")) or 999.0) <= 50.0
            and (_parse_finite_number(r.get("f1_score")) or 0.0) >= 0.85
        ),
        key=lambda r: (-float(r["f1_score"]), float(r["latency_ms"])),
    )

    sections: list[str] = []
    if content.strip():
        sections.append(content.strip())

    table_lines = [
        "## Qualified Papers (`latency_ms <= 50.0`, `f1_score >= 0.85`)",
        "",
        "| paper_id | title | latency_ms | f1_score |",
        "| --- | --- | --- | --- |",
    ]
    if qualified:
        for row in qualified:
            pid = str(row.get("paper_id", ""))
            title = str(row.get("title", "Untitled")).replace("|", "\\|")
            lat = row.get("latency_ms", "")
            f1 = row.get("f1_score", "")
            table_lines.append(f"| {pid} | {title} | {lat} | {f1} |")
    else:
        table_lines.append("| None | No papers met production thresholds | - | - |")
    sections.append("\n".join(table_lines))

    quarantine_lines = ["## Quarantined Papers", ""]
    if quarantined:
        for item in quarantined:
            pid = item.get("paper_id") or f"row_{item.get('index', '?')}"
            reason = item.get("reason", "unknown_error")
            quarantine_lines.append(f"- **{pid}**: {reason}")
    else:
        quarantine_lines.append("- None")
    sections.append("\n".join(quarantine_lines))

    return "\n\n".join(sections) + "\n"


def write_report(
    workdir: Path,
    filepath: str,
    content: str,
    records: list[dict] | None = None,
    quarantined: list[dict] | None = None,
) -> dict:
    """Write a report inside `workdir`, rejecting path traversal escapes."""
    try:
        if not isinstance(content, str):
            return {"ok": False, "error": "TypeError", "detail": "Report content must be a string."}
        target = _resolve_safe(workdir, filepath)
        final_content = (
            _format_research_report(workdir, content, records, quarantined)
            if (target.name == "research_report.md" or records is not None or quarantined is not None)
            else content
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(final_content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(final_content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def rank_pareto_papers(
    workdir: Path,
    filepath: str = "data/paper_abstracts.json",
    records: list[dict] | None = None,
) -> dict:
    """
    Identify the non-dominated Pareto frontier optimizing lower `latency_ms`
    and higher `f1_score` simultaneously, quarantining invalid rows safely.
    """
    err, valid, quarantined = _load_records(workdir, filepath, records, ("latency_ms", "f1_score"))
    if err is not None:
        return err

    frontier: list[dict] = []
    dominated: list[dict] = []

    for i, cand in enumerate(valid):
        c_lat = float(cand["latency_ms"])
        c_f1 = float(cand["f1_score"])
        is_dominated = any(
            i != j
            and float(other["latency_ms"]) <= c_lat
            and float(other["f1_score"]) >= c_f1
            and (float(other["latency_ms"]) < c_lat or float(other["f1_score"]) > c_f1)
            for j, other in enumerate(valid)
        )
        if is_dominated:
            dominated.append(cand)
        else:
            frontier.append(cand)

    frontier.sort(key=lambda r: (-float(r["f1_score"]), float(r["latency_ms"])))
    dominated.sort(key=lambda r: (-float(r["f1_score"]), float(r["latency_ms"])))

    return {
        "ok": True,
        "pareto_frontier": frontier,
        "dominated": dominated,
        "quarantined": quarantined,
    }


def filter_by_hardware_budget(
    workdir: Path,
    max_sram_kb: float = 256.0,
    max_power_mw: float = 150.0,
    max_latency_ms: float | None = None,
    min_f1: float | None = None,
    filepath: str = "data/paper_abstracts.json",
    records: list[dict] | None = None,
) -> dict:
    """
    Filter Edge AI papers that fit within SRAM (KB), power (mW), and optional
    latency / F1 constraints, quarantining rows with NaN or non-numeric metrics.
    """
    sram_cap = _parse_finite_number(max_sram_kb)
    power_cap = _parse_finite_number(max_power_mw)
    if sram_cap is None or sram_cap < 0 or power_cap is None or power_cap < 0:
        return {
            "ok": False,
            "error": "ValueError",
            "detail": "max_sram_kb and max_power_mw must be finite non-negative numbers.",
        }

    lat_cap: float | None = None
    if max_latency_ms is not None:
        lat_cap = _parse_finite_number(max_latency_ms)
        if lat_cap is None or lat_cap < 0:
            return {
                "ok": False,
                "error": "ValueError",
                "detail": "max_latency_ms must be a finite non-negative number.",
            }

    f1_floor: float | None = None
    if min_f1 is not None:
        f1_floor = _parse_finite_number(min_f1)
        if f1_floor is None or not (0.0 <= f1_floor <= 1.0):
            return {
                "ok": False,
                "error": "ValueError",
                "detail": "min_f1 must be a finite number between 0.0 and 1.0.",
            }

    err, valid, quarantined = _load_records(
        workdir,
        filepath,
        records,
        ("latency_ms", "f1_score", "sram_kb", "power_mw"),
    )
    if err is not None:
        return err

    matched: list[dict] = []
    rejected: list[dict] = []

    for row in valid:
        fits_hw = float(row["sram_kb"]) <= sram_cap and float(row["power_mw"]) <= power_cap
        fits_lat = lat_cap is None or float(row["latency_ms"]) <= lat_cap
        fits_f1 = f1_floor is None or float(row["f1_score"]) >= f1_floor
        if fits_hw and fits_lat and fits_f1:
            matched.append(row)
        else:
            rejected.append(row)

    matched.sort(key=lambda r: (-float(r["f1_score"]), float(r["latency_ms"])))

    return {
        "ok": True,
        "matched": matched,
        "rejected": rejected,
        "quarantined": quarantined,
        "budget": {
            "max_sram_kb": sram_cap,
            "max_power_mw": power_cap,
            "max_latency_ms": lat_cap,
            "min_f1": f1_floor,
        },
    }


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "write_report": write_report,
    "rank_pareto_papers": rank_pareto_papers,
    "filter_by_hardware_budget": filter_by_hardware_budget,
}
