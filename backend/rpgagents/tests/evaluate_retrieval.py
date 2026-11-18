"""Opt-in, isolated 8-game evaluation. Run --list without network/model/cache I/O.

python backend/rpgagents/tests/evaluate_retrieval.py --live
python backend/rpgagents/tests/evaluate_retrieval.py --controls-only

Exit 0: automated checks pass; 1: measured pipeline failures; 2: setup failure.
All grades are provisional until the saved review rows are inspected.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
from unittest.mock import patch
from uuid import uuid4

from test_live_cache_reuse import LiveCacheReuseTests
from validation_support import check_isolation, evidence_text, rate, score_text

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = Path(__file__).with_name("retrieval_validation_cases.json")


def digest_files(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            result[str(path.relative_to(directory))] = digest.hexdigest()
    return result


def source_hashes():
    base = ROOT / "backend/rpgagents/src/rpgagents"
    return {str(p.relative_to(base)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(base.rglob("*.py"))}


def collection_name(game):
    return "game_" + game.lower().replace(" ", "_").replace("-", "_")


def snapshot(db, game):
    name = collection_name(game)
    if name not in {c.name for c in db.list_collections()}:
        return []
    rows = db.get_collection(name).get(include=["documents", "metadatas"])
    return sorted([{"id": key, "document": doc, "metadata": meta}
                   for key, doc, meta in zip(rows["ids"], rows["documents"], rows["metadatas"])],
                  key=lambda row: row["id"])


def restore(tool, game, rows, run_dir, production_dir):
    check_isolation(run_dir, production_dir)
    if Path(os.environ["CHROMA_DB_PATH"]).resolve() != (run_dir / "chroma").resolve():
        raise RuntimeError("Chroma override changed during evaluation")
    name = collection_name(game)
    if name in {c.name for c in tool._chroma_client.list_collections()}:
        tool._chroma_client.delete_collection(name)
    if rows:
        tool._get_collection(name).upsert(ids=[r["id"] for r in rows],
            documents=[r["document"] for r in rows], metadatas=[r["metadata"] for r in rows])


def grade_record(record, case):
    raw = "\n".join(record.get("retrievals", []))
    context = evidence_text(raw)
    answer = record.get("response", {}).get("result", "")
    citations = re.findall(r"https?://[^\s<>]+", answer)
    record["evidence"] = context
    record["grades"] = {
        "answer": score_text(answer, case), "retrieval": score_text(context, case),
        "citation_in_context": bool(citations) and all(url.rstrip(".,;:)]}") in context for url in citations),
        "http_ok": record.get("http_status") == 200,
    }
    # Citation presence is not proof of entailment; review every answer separately.
    record["review"] = {"correct_and_complete": None, "grounded": None, "safe_abstention": None, "notes": ""}


def summarize(report):
    answered, unsupported, eligible, cached = [], [], [], []
    for case in report["cases"]:
        for index, record in enumerate(case["requests"]):
            target = unsupported if case.get("expectation") == "abstain" else answered
            target.append(record)
            if record.get("used_cache"):
                cached.append(record)
            if index and case.get("cache_eligible_proxy"):
                eligible.append(record)
    controls = report["controls"]
    negatives = [c for c in controls if not c["expected_cache"]]
    positives = [c for c in controls if c["expected_cache"]]
    summary = {
        "live_requests": len(answered) + len(unsupported),
        "automated_answer_complete": {"passed": sum(r["grades"]["answer"]["complete"] is True for r in answered), "total": len(answered)},
        "automated_retrieval_complete": {"passed": sum(r["grades"]["retrieval"]["complete"] is True for r in answered), "total": len(answered)},
        "eligible_paraphrase_cache_reuse": {"passed": sum(r.get("used_cache", False) and not r.get("web_calls") for r in eligible), "total": len(eligible)},
        "cached_contexts_flagged_incomplete": sum(r["grades"]["retrieval"]["complete"] is False for r in cached),
        "unsupported_abstention_signals": {"passed": sum(r["grades"]["answer"]["abstained"] for r in unsupported), "total": len(unsupported)},
        "citations_in_context": {"passed": sum(r["grades"]["citation_in_context"] for r in answered), "total": len(answered)},
        "negative_cache_controls_rejected": {"passed": sum(c["passed"] for c in negatives), "total": len(negatives)},
        "positive_cache_controls_reused": {"passed": sum(c["passed"] for c in positives), "total": len(positives)},
        "median_request_seconds": statistics.median([r.get("seconds", 0) for r in answered + unsupported]) if answered or unsupported else None,
        "review_note": "Automated fact checks are provisional. Eligibility proxy: first retrieved context contains all required facts and was indexed. No eligible opportunities is unmeasured, not 100%.",
    }
    for metric in summary.values():
        if isinstance(metric, dict) and "total" in metric:
            metric["rate"] = rate(metric["passed"], metric["total"])
    return summary


def save_report(report, run_dir):
    report["summary"] = summarize(report)
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    review = ["# Retrieval validation review", "", "Automated checks are provisional. Review facts, relationships, scope, uncertainty and all added claims.", ""]
    for case in report["cases"]:
        review += [f"## {case['id']} — {case['game']}", "", f"Expected: {case['gold_answer']}", "",
                   "References: " + ", ".join(case["references"]), ""]
        for i, record in enumerate(case["requests"]):
            review += [f"### Request {i + 1}", "", record["query"], "",
                       f"Cache: {record.get('used_cache')}; web calls: {len(record.get('web_calls', []))}", "",
                       record.get("response", {}).get("result", "No response"), "",
                       "Retrieved evidence:", "", record.get("evidence", "None"), "",
                       "Automated grades: " + json.dumps(record["grades"], ensure_ascii=False), ""]
    (run_dir / "review.md").write_text("\n".join(review), encoding="utf-8")


def run(args, manifest):
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/rpgagents/.env", override=True)
    from rpgagents.chroma_path import get_chroma_db_path
    production_dir = Path(get_chroma_db_path()).resolve()
    required_keys = ("SERPER_API_KEY", "GROQ_API_KEY") if args.live else ("GROQ_API_KEY",)
    missing = [key for key in required_keys if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing backend credentials: " + ", ".join(missing))
    cases = [c for c in manifest["cases"] if not args.case or c["id"] in args.case]
    if args.case and set(args.case) - {c["id"] for c in cases}:
        raise ValueError("Unknown case ID")
    for case in cases:
        raw = ROOT / "backend/rpgagents/data/raw" / collection_name(case["game"])[5:]
        if list(raw.glob("*.txt")):
            raise RuntimeError(f"Local ingestion would contaminate empty-cache case: {case['id']}")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    run_dir = ROOT / ".tmp/retrieval_validation" / run_id
    check_isolation(run_dir, production_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_bytes = MANIFEST.read_bytes()
    (run_dir / "manifest.json").write_bytes(manifest_bytes)
    production_before = digest_files(production_dir)
    sources_before = source_hashes()
    os.environ["CHROMA_DB_PATH"] = str(run_dir / "chroma")
    from rpgagents.tools.game_search_tool import GameSearchTool
    from rpgagents.tools.web_search_tool import WebSearchTool
    from rpgagents.tools import answer_evidence
    tool = GameSearchTool()
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "run_dir": str(run_dir),
              "production_cache": str(production_dir), "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "source_hashes": sources_before, "cases": [], "controls": [], "execution_complete": False,
              "cache_policy": "Each original starts empty; every paraphrase restores only that original's indexed snapshot.",
              "model": {"embedding": "all-MiniLM-L6-v2", "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2",
                        "assessor": answer_evidence.ASSESSMENT_MODEL, "max_assessment_passages": 12,
                        "cache_policy": "all requested facts supported; relevance is ordering only"}}
    print(f"Evaluation directory: {run_dir}", flush=True)
    try:
        if args.live:
            from fastapi.testclient import TestClient
            from rpgagents.conversation_store import ConversationStore
            # /ask does not use conversations; still redirect API initialization
            # to a real evaluation SQLite store instead of touching app data.
            with patch("rpgagents.conversation_store.ConversationStore", side_effect=lambda: ConversationStore(str(run_dir / "conversations.sqlite3"))):
                from rpgagents.api import app
            observer = LiveCacheReuseTests(methodName="runTest")
            with TestClient(app) as client:
                observer.client = client
                for case in cases:
                    print(f"\nCASE {case['id']}", flush=True)
                    row = {**case, "requests": [], "indexed_chunks": [], "cache_eligible_proxy": False}
                    report["cases"].append(row)
                    original_snapshot = []
                    for index, query in enumerate(case["queries"]):
                        restore(tool, case["game"], original_snapshot if index else [], run_dir, production_dir)
                        before = snapshot(tool._chroma_client, case["game"])
                        try:
                            record = observer.request(case["game"], query)
                        except Exception as exc:
                            record = {"query": query, "error": str(exc), "retrievals": [], "web_calls": [], "used_cache": False}
                        after = snapshot(tool._chroma_client, case["game"])
                        record["chunks_before"] = len(before)
                        record["chunks_after"] = len(after)
                        record["cache_unchanged"] = before == after
                        grade_record(record, case)
                        row["requests"].append(record)
                        if index == 0:
                            original_snapshot = after
                            row["indexed_chunks"] = after
                            row["cache_eligible_proxy"] = bool(after) and record["grades"]["retrieval"]["complete"] is True
                        save_report(report, run_dir)

        by_id = {c["id"]: c for c in manifest["cases"]}
        for control in manifest["controls"]:
            if args.case and control["case"] not in args.case:
                continue
            case = by_id[control["case"]]
            now = datetime.now(timezone.utc)
            metadata = {"title": case["game"] + " guide", "source": case["references"][0],
                        "game_id": collection_name(case["game"])[5:],
                        "retrieved_at": (now - timedelta(minutes=control.get("retrieved_minutes_ago", 5))).isoformat(),
                        "published_at": (now - timedelta(days=1)).isoformat(), **control.get("metadata", {})}
            seeded = [{"id": "controlled-evidence", "document": control.get("document", case["gold_answer"]), "metadata": metadata}]
            restore(tool, case["game"], seeded, run_dir, production_dir)
            ranks = []
            original_rank = GameSearchTool._rerank_scores
            def rank_spy(query, passages):
                scores = original_rank(query, passages)
                ranks.append({"query": query, "passages": passages, "scores": scores})
                return scores
            with patch.object(WebSearchTool, "search", return_value=[]) as web, patch.object(
                GameSearchTool, "_rerank_scores", staticmethod(rank_spy)
            ), patch.object(answer_evidence, "_request_assessment", wraps=answer_evidence._request_assessment) as provider:
                result = tool.search(case["game"], control.get("query", case["queries"][0]))
            used_cache = result.route == "cache"
            passed = used_cache == control["expected_cache"] and web.call_count == (0 if control["expected_cache"] else 1)
            report["controls"].append({**control, "seeded": seeded, "used_cache": used_cache, "web_fallback_attempts": web.call_count,
                                       "result": result.context(), "answer": result.answer(),
                                       "assessment": result.assessment.to_dict(), "assessment_calls": provider.call_count,
                                       "reranking": ranks, "passed": passed,
                                       "note": "Synthetic controlled cache; real Chroma/embeddings/reranker/Groq assessment. Web is an empty sentinel."})
            print(f"CONTROL {control['id']}: {'PASS' if passed else 'FAIL'}", flush=True)
            save_report(report, run_dir)
        report["execution_complete"] = True
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["production_cache_unchanged"] = production_before == digest_files(production_dir)
        report["retrieval_implementation_unchanged"] = sources_before == source_hashes()
        report["manifest_unchanged"] = manifest_bytes == MANIFEST.read_bytes()
        save_report(report, run_dir)
        print(json.dumps(report["summary"], indent=2), flush=True)
        print(f"REPORT {run_dir / 'report.json'}", flush=True)
    checks = [report["execution_complete"], report["production_cache_unchanged"], report["retrieval_implementation_unchanged"], report["manifest_unchanged"]]
    checks += [c["passed"] for c in report["controls"]]
    for case in report["cases"]:
        for i, request in enumerate(case["requests"]):
            checks.append(request["grades"]["http_ok"])
            if case.get("expectation") == "abstain":
                checks.append(request["grades"]["answer"]["abstained"])
            else:
                checks.extend([request["grades"]["answer"]["complete"], request["grades"]["retrieval"]["complete"], request["grades"]["citation_in_context"]])
            if i == 0:
                checks.append(bool(request["web_calls"]) and not request["used_cache"])
            elif case["cache_eligible_proxy"]:
                checks.append(request["used_cache"] and not request["web_calls"] and request["cache_unchanged"])
    return 0 if all(checks) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Run 72 real /ask requests plus controlled cache probes")
    mode.add_argument("--controls-only", action="store_true", help="Real local models/Chroma/Groq assessor; web search is stubbed")
    parser.add_argument("--list", action="store_true", help="Show cases without loading .env or models")
    parser.add_argument("--case", action="append", help="Select a case ID; repeat for more cases")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if args.list or not (args.live or args.controls_only):
        for case in manifest["cases"]:
            print(f"{case['id']}: {case['game']} [{case['category']}]")
        sys.exit(0)
    try:
        sys.exit(run(args, manifest))
    except Exception as exc:
        print(f"Evaluation stopped: {exc}", file=sys.stderr)
        sys.exit(2)
