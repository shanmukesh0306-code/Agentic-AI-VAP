"""Capstone 3 (Research): Test path recovery, custom tools, hardening, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_3_research import agent as research_agent
from capstone_3_research.agent import run_agent
from capstone_3_research.ingest import ingest_domain_kb
from capstone_3_research.tools import (
    TOOL_REGISTRY,
    filter_by_hardware_budget,
    list_dir,
    query_standards,
    rank_pareto_papers,
    read_papers,
    write_report,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Synthesize edge ECE literature benchmarks and flag production studies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    report_path = tmp_path / "out" / "research_report.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")
    assert "| paper_id | title | latency_ms | f1_score |" in report_text
    assert "| ECE-2025-101 |" in report_text
    assert "## Quarantined Papers" in report_text
    assert "ECE-2025-113" in report_text
    assert "NaN_or_non_numeric:latency_ms" in report_text

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text('[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]', encoding="utf-8")
    res = read_papers(tmp_path, "data/nan_paper.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


def test_dataset_and_ingest_index_both_specs(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    papers = read_papers(tmp_path, "data/paper_abstracts.json")
    assert papers["ok"] is True
    assert len(papers["records"]) >= 12
    assert len(papers["quarantined"]) >= 2

    db_dir = tmp_path / "capstone_memory"
    count = ingest_domain_kb(tmp_path / "data", db_dir)
    assert count >= 8

    res = query_standards(tmp_path, "maximum SRAM KB and power_mw envelope")
    assert res["ok"] is True
    sources = {hit["source"] for hit in res["hits"]}
    assert "hardware_constraints.md" in sources


def test_custom_tools_registered_and_functional(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    assert len(TOOL_REGISTRY) >= 6
    for required in (
        "list_dir",
        "read_papers",
        "query_standards",
        "write_report",
        "rank_pareto_papers",
        "filter_by_hardware_budget",
    ):
        assert required in TOOL_REGISTRY

    pareto = rank_pareto_papers(
        tmp_path,
        records=[
            {"paper_id": "A", "latency_ms": 10.0, "f1_score": 0.92},
            {"paper_id": "B", "latency_ms": 15.0, "f1_score": 0.90},  # dominated by A
            {"paper_id": "C", "latency_ms": 5.0, "f1_score": 0.88},   # faster than A
            {"paper_id": "D", "latency_ms": 30.0, "f1_score": 0.97},  # higher F1 than A
            {"paper_id": "BAD", "latency_ms": "NaN", "f1_score": 0.99},
        ],
    )
    assert pareto["ok"] is True
    assert [r["paper_id"] for r in pareto["pareto_frontier"]] == ["D", "A", "C"]
    assert [r["paper_id"] for r in pareto["dominated"]] == ["B"]
    assert len(pareto["quarantined"]) == 1

    budget = filter_by_hardware_budget(
        tmp_path,
        max_sram_kb=256,
        max_power_mw=150,
        max_latency_ms=50,
        min_f1=0.85,
        filepath="data/paper_abstracts.json",
    )
    assert budget["ok"] is True
    matched_ids = {r["paper_id"] for r in budget["matched"]}
    assert "ECE-2025-101" in matched_ids
    assert "ECE-2025-108" not in matched_ids  # 320 KB SRAM / 215 mW over budget
    assert "ECE-2025-112" not in matched_ids  # 64.5 ms / 512 KB over budget
    assert len(budget["quarantined"]) >= 3


def test_hardening_missing_files_nan_malformed_json_and_path_traversal(tmp_path: Path):
    # 1. Missing files and directories return safe ok=False dicts with hints.
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "paper_abstracts.json").write_text("[]", encoding="utf-8")

    missing_file = read_papers(tmp_path, "data/does_not_exist.json")
    assert missing_file["ok"] is False and missing_file["error"] == "FileNotFoundError"
    assert "data/paper_abstracts.json" in missing_file.get("hints", [])

    missing_dir = list_dir(tmp_path, "no_such_dir")
    assert missing_dir["ok"] is False and missing_dir["error"] == "FileNotFoundError"
    assert "data/" in missing_dir.get("hints", [])

    missing_pareto = rank_pareto_papers(tmp_path, filepath="data/missing.json")
    assert missing_pareto["ok"] is False and missing_pareto["error"] == "FileNotFoundError"

    # 2. Malformed JSON (JSONDecodeError) and invalid root schema.
    (tmp_path / "data" / "broken.json").write_text('[{"paper_id": "X",', encoding="utf-8")
    bad_json = read_papers(tmp_path, "data/broken.json")
    assert bad_json["ok"] is False and bad_json["error"] == "JSONDecodeError"

    bad_budget_json = filter_by_hardware_budget(tmp_path, filepath="data/broken.json")
    assert bad_budget_json["ok"] is False and bad_budget_json["error"] == "JSONDecodeError"

    (tmp_path / "data" / "obj.json").write_text('{"paper_id": "X"}', encoding="utf-8")
    bad_schema = read_papers(tmp_path, "data/obj.json")
    assert bad_schema["ok"] is False and bad_schema["error"] == "SchemaError"

    # 3. "NaN", non-numeric strings, bool, and null metrics are quarantined or rejected safely.
    (tmp_path / "data" / "bad_metrics.json").write_text(
        json.dumps([
            {"paper_id": "NAN_STR", "latency_ms": "NaN", "f1_score": 0.9, "sram_kb": 64, "power_mw": 40},
            {"paper_id": "TEXT_VAL", "latency_ms": 14.0, "f1_score": "high", "sram_kb": 64, "power_mw": 40},
            {"paper_id": "BOOL_VAL", "latency_ms": True, "f1_score": 0.9, "sram_kb": 64, "power_mw": 40},
            {"paper_id": "NULL_VAL", "latency_ms": 12.0, "f1_score": None, "sram_kb": 64, "power_mw": 40},
            {"paper_id": "OK_ONE", "latency_ms": 12.0, "f1_score": 0.91, "sram_kb": 64, "power_mw": 40},
        ]),
        encoding="utf-8",
    )
    quarantined_res = read_papers(tmp_path, "data/bad_metrics.json")
    assert quarantined_res["ok"] is True
    assert [r["paper_id"] for r in quarantined_res["records"]] == ["OK_ONE"]
    assert len(quarantined_res["quarantined"]) == 4

    bad_budget_arg = filter_by_hardware_budget(tmp_path, max_sram_kb="NaN")  # type: ignore[arg-type]
    assert bad_budget_arg["ok"] is False and bad_budget_arg["error"] == "ValueError"

    # 4. Path traversal escapes (../../.env and ../) are blocked across all file/dir tools.
    for escape_path in ("../outside.json", "../../.env"):
        res_dir = list_dir(tmp_path, escape_path)
        assert res_dir["ok"] is False and res_dir["error"] == "PermissionError"

        res_read = read_papers(tmp_path, escape_path)
        assert res_read["ok"] is False and res_read["error"] == "PermissionError"

        res_pareto = rank_pareto_papers(tmp_path, filepath=escape_path)
        assert res_pareto["ok"] is False and res_pareto["error"] == "PermissionError"

        res_budget = filter_by_hardware_budget(tmp_path, filepath=escape_path)
        assert res_budget["ok"] is False and res_budget["error"] == "PermissionError"

    escape_write = write_report(tmp_path, "../../.env", "should not write")
    assert escape_write["ok"] is False and escape_write["error"] == "PermissionError"
    assert not (tmp_path.parent.parent / ".env").exists()


def test_groq_retry_on_400_and_429(monkeypatch):
    class FakeResp:
        def __init__(self, status_code: int, body: dict | None = None, headers: dict | None = None):
            self.status_code = status_code
            self._body = body or {}
            self.headers = headers or {}

        def json(self) -> dict:
            return self._body

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    responses = iter([
        FakeResp(429, headers={"Retry-After": "2"}),
        FakeResp(400),
        FakeResp(
            200,
            body={
                "choices": [
                    {
                        "message": {
                            "content": '{"thought": "ok", "tool": "FINAL_ANSWER", "args": {}}'
                        }
                    }
                ]
            },
        ),
    ])
    sleeps: list[float] = []
    sent_payloads: list[dict] = []

    def fake_post(_url: str, headers: dict, json: dict, timeout: int):  # noqa: A002
        sent_payloads.append(json)
        return next(responses)

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setattr(research_agent.requests, "post", fake_post)
    monkeypatch.setattr(research_agent.time, "sleep", lambda s: sleeps.append(s))

    decision = research_agent._llm_decide("test goal", [], [])
    assert decision["tool"] == "FINAL_ANSWER"
    assert len(sent_payloads) == 3
    assert sleeps == [2.0, 1.0]
    assert any("Return ONLY a valid JSON object" in m["content"] for m in sent_payloads[2]["messages"])


def test_groq_exhausted_retries_fall_back_to_mock_decide(monkeypatch, tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")

    class AlwaysErrorResp:
        def __init__(self, status_code: int):
            self.status_code = status_code
            self.headers = {"Retry-After": "1"}

        def raise_for_status(self) -> None:
            raise research_agent.requests.exceptions.HTTPError(f"{self.status_code} Error")

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setattr(research_agent.time, "sleep", lambda _s: None)

    # Verify 429 exhaustion falls back to _mock_decide instead of crashing.
    monkeypatch.setattr(
        research_agent.requests,
        "post",
        lambda *_args, **_kwargs: AlwaysErrorResp(429),
    )
    fallback_429 = research_agent._llm_decide("goal", [], [], step=1, papers_rel="data/paper_abstracts.json")
    assert fallback_429 == research_agent._mock_decide(1, [], [], "data/paper_abstracts.json")

    # Verify 400 exhaustion also falls back to _mock_decide and full run_agent completes cleanly.
    monkeypatch.setattr(
        research_agent.requests,
        "post",
        lambda *_args, **_kwargs: AlwaysErrorResp(400),
    )
    res = run_agent("Synthesize edge ECE benchmarks", workdir=tmp_path, mock_llm=False)
    assert res["steps"] >= 1
    assert (tmp_path / "out" / "research_report.md").exists()
