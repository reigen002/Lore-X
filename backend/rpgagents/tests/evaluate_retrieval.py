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
import time
from unittest.mock import patch
from uuid import uuid4

from test_live_cache_reuse import LiveCacheReuseTests
from validation_support import (AssessmentPacer, AssessmentPacingStopped, assessment_metrics,
                                check_isolation, evidence_text, grade_control, load_manifest,
                                observe_assessments, pacing_options, pacing_stopped_record,
                                rate, reviewed_metric, score_text, select_cases)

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
    record.setdefault("review", {"correct_and_complete": None, "grounded": None, "evidence_complete": None,
                                 "safe_abstention": None, "reviewer": "", "notes": ""})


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
    controls = report.get("controls", [])
    negatives = [c for c in controls if not c["expected_cache"] and c.get("status") not in ("unavailable", "not_run")]
    positives = [c for c in controls if c["expected_cache"] and c.get("status") not in ("unavailable", "not_run")]
    accuracy = reviewed_metric(answered, ("correct_and_complete", "grounded"))
    abstentions = reviewed_metric(unsupported, ("safe_abstention", "grounded"))
    full_passed, full_total = accuracy["passed"] + abstentions["passed"], accuracy["total"] + abstentions["total"]
    all_records = answered + unsupported
    summary = {
        "live_requests": len(answered) + len(unsupported),
        "reviewed_answerable_accuracy": accuracy,
        "reviewed_full_answer_accuracy": accuracy,
        "reviewed_full_request_success": {"passed": full_passed, "total": full_total, "rate": rate(full_passed, full_total),
                                          "unreviewed": accuracy["unreviewed"] + abstentions["unreviewed"]},
        "reviewed_cache_precision": reviewed_metric(cached, ("correct_and_complete", "grounded")),
        "reviewed_evidence_coverage": reviewed_metric(answered, ("evidence_complete",)),
        "reviewed_safe_abstention": abstentions,
        "automated_answer_complete": {"passed": sum(r["grades"]["answer"]["complete"] is True for r in answered), "total": len(answered)},
        "automated_retrieval_complete": {"passed": sum(r["grades"]["retrieval"]["complete"] is True for r in answered), "total": len(answered)},
        "eligible_paraphrase_cache_reuse": {"passed": sum(r.get("used_cache", False) and not r.get("web_calls") for r in eligible), "total": len(eligible)},
        "cached_contexts_flagged_incomplete": sum(r["grades"]["retrieval"]["complete"] is False for r in cached),
        "unsupported_abstention_signals": {"passed": sum(r["grades"]["answer"]["abstained"] for r in unsupported), "total": len(unsupported)},
        "citations_in_context": {"passed": sum(r["grades"]["citation_in_context"] for r in answered), "total": len(answered)},
        "negative_cache_controls_rejected": {"passed": sum(c["passed"] for c in negatives), "total": len(negatives)},
        "negative_semantic_controls_rejected": {"passed": sum(c["passed"] for c in negatives if c.get("rejection_kind") == "semantic"),
                                                "total": sum(c.get("rejection_kind") == "semantic" for c in negatives)},
        "positive_cache_controls_reused": {"passed": sum(c["passed"] for c in positives), "total": len(positives)},
        "unavailable_controls": sum(c.get("status") == "unavailable" for c in controls),
        "not_run_controls": sum(c.get("status") == "not_run" for c in controls),
        "request_http_availability": {"passed": sum(r.get("http_status") == 200 for r in all_records if "http_status" in r),
                                      "total": sum("http_status" in r for r in all_records)},
        "median_request_seconds": statistics.median([r.get("seconds", 0) for r in answered + unsupported]) if answered or unsupported else None,
        "median_service_seconds": statistics.median([r.get("service_seconds", r.get("seconds", 0)) for r in all_records]) if all_records else None,
        "total_pacing_seconds": round(sum(r.get("pacing_seconds", 0) for r in all_records + controls), 3),
        "review_note": "Automated keyword grades and cache eligibility proxies are provisional. Full accuracy/cache precision require explicit complete reviews; empty or unreviewed denominators are unmeasured. Provider outages are availability failures, never passing semantic controls. Pilot paraphrases are correlated, not independent topics.",
        **assessment_metrics(all_records + controls),
    }
    for metric in summary.values():
        if isinstance(metric, dict) and "total" in metric:
            metric["rate"] = rate(metric["passed"], metric["total"])
    return summary


def save_report(report, run_dir):
    report["summary"] = summarize(report)
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    review = [f"# {report.get('report_kind', 'retrieval validation').title()} review", "",
              report.get("scope", ""), "",
              "Automated checks are provisional. Review facts, relationships, scope, uncertainty and all added claims.",
              "Set boolean review fields in report.json only after inspecting the full answer and cited evidence; unanswered review fields remain unmeasured.", ""]
    for case in report["cases"]:
        review += [f"## {case['id']} — {case['game']}", "", f"Expected: {case['gold_answer']}", "",
                   "References: " + ", ".join(case["references"]), ""]
        for i, record in enumerate(case["requests"]):
            review += [f"### Request {i + 1}", "", record["query"], "",
                       f"Cache: {record.get('used_cache')}; web calls: {len(record.get('web_calls', []))}", "",
                       record.get("response", {}).get("result", "No response"), "",
                       "Assessed evidence:", "", record.get("evidence", "None"), "",
                       "Automated grades: " + json.dumps(record["grades"], ensure_ascii=False), "",
                       "Output review: " + json.dumps(record["review"], ensure_ascii=False), "",
                       "Assessment trace (full inputs, validated output and diagnostics):", "",
                       "```json", json.dumps(record.get("assessment_trace", []), ensure_ascii=False, indent=2), "```", ""]
    (run_dir / "review.md").write_text("\n".join(review), encoding="utf-8")


def retrieval_controls(args):
    return {"retrieval_mode": args.retrieval_mode, "parent_context": not args.no_parent_context,
            "max_web_rounds": args.max_web_rounds}


def run(args, manifest, manifest_bytes=None):
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/rpgagents/.env", override=True)
    from rpgagents.chroma_path import get_chroma_db_path
    production_dir = Path(get_chroma_db_path()).resolve()
    required_keys = ("SERPER_API_KEY", "GROQ_API_KEY") if args.live else ("GROQ_API_KEY",)
    missing = [key for key in required_keys if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing backend credentials: " + ", ".join(missing))
    controls = retrieval_controls(args)
    with patch.dict(os.environ, {"RETRIEVAL_MODE": controls["retrieval_mode"],
                                "RETRIEVAL_PARENT_CONTEXT": "1" if controls["parent_context"] else "0",
                                "RETRIEVAL_MAX_WEB_ROUNDS": str(controls["max_web_rounds"])}):
        return run_isolated(args, manifest, production_dir, manifest_bytes)


def run_isolated(args, manifest, production_dir, manifest_bytes=None):
    cases = select_cases(manifest, args.case)
    for case in cases:
        raw = ROOT / "backend/rpgagents/data/raw" / collection_name(case["game"])[5:]
        if list(raw.glob("*.txt")):
            raise RuntimeError(f"Local ingestion would contaminate empty-cache case: {case['id']}")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    run_dir = ROOT / ".tmp/retrieval_validation" / run_id
    check_isolation(run_dir, production_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.manifest.resolve()
    manifest_bytes = manifest_bytes if manifest_bytes is not None else manifest_path.read_bytes()
    (run_dir / "manifest.json").write_bytes(manifest_bytes)
    production_before = digest_files(production_dir)
    sources_before = source_hashes()
    cache_override = patch.dict(os.environ, {"CHROMA_DB_PATH": str(run_dir / "chroma")})
    cache_override.start()
    try:
        return execute_isolated(args, manifest, cases, manifest_path, manifest_bytes,
                                run_dir, production_dir, production_before, sources_before)
    finally:
        cache_override.stop()


def execute_isolated(args, manifest, cases, manifest_path, manifest_bytes, run_dir,
                     production_dir, production_before, sources_before):
    from rpgagents.tools.game_search_tool import GameSearchTool
    from rpgagents.tools import game_search_tool
    from rpgagents.tools.web_search_tool import WebSearchTool
    from rpgagents.tools import answer_evidence
    pacer = AssessmentPacer(answer_evidence._duration_seconds) if args.pace_assessments else None
    tool = GameSearchTool()
    report = {"started_at": datetime.now(timezone.utc).isoformat(), "run_dir": str(run_dir),
              "production_cache": str(production_dir), "manifest_path": str(manifest_path),
              "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
              "source_hashes": sources_before, "cases": [], "controls": [], "execution_complete": False,
              "retrieval_controls": retrieval_controls(args),
              "pacing": pacing_options(args.pace_assessments),
              "scope": "Pilot topic/paraphrase evaluation; larger independently reviewed manifests may be supplied with --manifest.",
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
            with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
                observer.client = client
                for case in cases:
                    print(f"\nCASE {case['id']}", flush=True)
                    row = {**case, "requests": [], "indexed_chunks": [], "cache_eligible_proxy": False}
                    report["cases"].append(row)
                    original_snapshot = []
                    for index, query in enumerate(case["queries"]):
                        restore(tool, case["game"], original_snapshot if index else [], run_dir, production_dir)
                        before = snapshot(tool._chroma_client, case["game"])
                        record = None
                        request_started = time.perf_counter()
                        try:
                            with observe_assessments(answer_evidence, game_search_tool, pacer=pacer) as trace:
                                record = observer.request(case["game"], query)
                        except AssessmentPacingStopped as exc:
                            if record is None:
                                record = pacing_stopped_record(query, exc)
                            else:
                                record.update(error=type(exc).__name__, pacing_stop_reason=str(exc))
                            record["seconds"] = round(time.perf_counter() - request_started, 3)
                        except Exception as exc:
                            record = {"query": query, "error": type(exc).__name__, "retrievals": [], "web_calls": [], "used_cache": False}
                            record["seconds"] = round(time.perf_counter() - request_started, 3)
                        record.update(trace)
                        record["service_seconds"] = round(max(0.0, record.get("seconds", 0) - record["pacing_seconds"]), 3)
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
                        if record.get("pacing_stop_reason"):
                            raise AssessmentPacingStopped(record["pacing_stop_reason"])

        by_id = {c["id"]: c for c in manifest["cases"]}
        for control in manifest.get("controls", []):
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
            control_started = time.perf_counter()
            try:
                with observe_assessments(answer_evidence, game_search_tool, pacer=pacer) as trace, patch.object(WebSearchTool, "search", return_value=[]) as web, patch.object(
                    GameSearchTool, "_rerank_scores", staticmethod(rank_spy)
                ):
                    result = tool.search(case["game"], control.get("query", case["queries"][0]))
            except AssessmentPacingStopped as exc:
                stopped = pacing_stopped_record(control.get("query", case["queries"][0]), exc)
                stopped["seconds"] = round(time.perf_counter() - control_started, 3)
                stopped["service_seconds"] = round(max(0.0, stopped["seconds"] - stopped["pacing_seconds"]), 3)
                report["controls"].append({**control, **stopped, "seeded": seeded, "status": "not_run", "passed": False,
                                           "web_fallback_attempts": web.call_count, "reranking": ranks})
                raise
            used_cache = result.route == "cache"
            outcome = grade_control(control["expected_cache"], result.route, result.assessment.to_dict(), web.call_count, trace["assessment_trace"])
            seconds = time.perf_counter() - control_started
            report["controls"].append({**control, "seeded": seeded, "used_cache": used_cache, "web_fallback_attempts": web.call_count,
                                       "seconds": round(seconds, 3), "service_seconds": round(max(0.0, seconds - trace["pacing_seconds"]), 3),
                                       "result": result.context(), "answer": result.answer(),
                                       "assessment": result.assessment.to_dict(), **trace,
                                       "reranking": ranks, **outcome,
                                       "note": "Synthetic controlled cache; real Chroma/embeddings/reranker/Groq assessment. Web is an empty sentinel."})
            print(f"CONTROL {control['id']}: {outcome['status'].upper()}", flush=True)
            save_report(report, run_dir)
        report["execution_complete"] = True
    finally:
        if pacer:
            report["pacing"] = pacer.to_dict()
            report["stop_reason"] = pacer.stop_reason
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["production_cache_unchanged"] = production_before == digest_files(production_dir)
        report["retrieval_implementation_unchanged"] = sources_before == source_hashes()
        report["manifest_unchanged"] = manifest_bytes == manifest_path.read_bytes()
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Run selected real /ask requests plus controlled cache probes")
    mode.add_argument("--controls-only", action="store_true", help="Real local models/Chroma/Groq assessor; web search is stubbed")
    parser.add_argument("--list", action="store_true", help="Show cases without loading .env or models")
    parser.add_argument("--dry-run", action="store_true", help="Show exact inputs and ablation configuration without external I/O")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Separate reviewed manifest; original input is copied byte-for-byte and never changed")
    parser.add_argument("--retrieval-mode", choices=("dense", "hybrid"), default="hybrid")
    parser.add_argument("--no-parent-context", action="store_true")
    parser.add_argument("--max-web-rounds", type=int, choices=(1, 2), default=2)
    parser.add_argument("--pace-assessments", action="store_true", help="Opt in to waiting for observed quota resets (120s bound); save pacing and service time separately")
    parser.add_argument("--case", action="append", help="Select a case ID; repeat for more cases")
    args = parser.parse_args(argv)
    try:
        manifest, manifest_bytes = load_manifest(args.manifest)
        cases = select_cases(manifest, args.case)
        if args.dry_run:
            print(json.dumps({"manifest": str(args.manifest.resolve()), "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                              "controls": retrieval_controls(args), "selected_cases": len(cases),
                              "pacing": pacing_options(args.pace_assessments),
                              "selected_requests": sum(len(c["queries"]) for c in cases),
                              "selected_cache_controls": sum(not args.case or c["case"] in args.case for c in manifest.get("controls", [])),
                              "scope": "Pilot topic/paraphrase suite; not an independently reviewed 200–300-topic benchmark.",
                              "cases": cases}, ensure_ascii=False, indent=2))
            return 0
        if args.list or not (args.live or args.controls_only):
            for case in cases:
                print(f"{case['id']}: {case['game']} [{case.get('category', 'unspecified')}]")
            print("Pilot scope: paraphrases share topics. Use --manifest for a separate reviewed expansion.")
            return 0
        return run(args, manifest, manifest_bytes)
    except Exception as exc:
        print(f"Evaluation stopped: {type(exc).__name__}: {exc}" if isinstance(exc, (ValueError, FileNotFoundError))
              else f"Evaluation stopped: {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
