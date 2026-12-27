"""Opt-in oracle pilot: complete curated evidence -> real assessor -> source-bound renderer.

--list and --dry-run read local fixtures only. --live calls Groq, never Chroma/web.
This tests assessment/rendering with supplied evidence, not retrieval or general accuracy.
Fixture passages are reviewed source paraphrases, not downloaded verbatim source pages.
"""
import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlparse
from uuid import uuid4

from evaluate_retrieval import grade_record, save_report, summarize
from validation_support import (AssessmentPacer, AssessmentPacingStopped, evidence_text, load_manifest,
                                observe_assessments, pacing_options, pacing_stopped_record, select_cases)

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = Path(__file__).with_name("oracle_evidence_pilot.json")
SCOPE = ("Small oracle pilot using curated source paraphrases. Measures assessor/renderer behavior with complete supplied "
         "evidence; no retrieval, web search or Chroma. Not a held-out 200–300-topic benchmark or a measured accuracy claim.")


def validate_oracle_manifest(manifest):
    seen = set()
    for case in manifest.get("cases", []):
        if not case.get("id") or case["id"] in seen:
            raise ValueError("Oracle case IDs must be unique and nonempty")
        seen.add(case["id"])
        queries = case.get("queries")
        if not case.get("game") or not isinstance(queries, list) or not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError("Oracle cases require a game and nonempty queries")
        if case.get("expectation", "answer") != "answer" or not case.get("gold_answer") or not case.get("facts"):
            raise ValueError("Oracle pilot requires answerable cases with expected facts")
        review = case.get("evidence_review", {})
        if review.get("complete") is not True or not review.get("method") or not review.get("checked_on"):
            raise ValueError("Oracle evidence needs an explicit complete source review")
        date.fromisoformat(review["checked_on"])
        passages = case.get("passages", [])
        if not isinstance(passages, list) or not passages or len(passages) > 12 or any(not isinstance(p, dict) for p in passages):
            raise ValueError("Oracle cases require 1–12 complete evidence passages")
        ids = set()
        for passage in passages:
            if not passage.get("id") or passage["id"] in ids or not passage.get("text", "").strip():
                raise ValueError("Oracle passage IDs must be unique and texts nonempty")
            ids.add(passage["id"])
            source = passage.get("source", "")
            url = urlparse(source)
            if url.scheme not in ("https", "http") or not url.netloc or source not in case.get("references", []):
                raise ValueError("Every oracle passage must cite a reviewed case reference")


def evaluate_case(case, query=None, *, pacer=None):
    # Package initialization imports retrieval classes, but this path never constructs
    # a retrieval tool/client, loads local models, accesses Chroma or searches the web.
    from rpgagents.tools import answer_evidence
    query = query or case["queries"][0]
    passages = [answer_evidence.EvidencePassage(**p) for p in case["passages"]]
    started = time.perf_counter()
    with observe_assessments(answer_evidence, pacer=pacer) as trace:
        assessment = answer_evidence.assess_evidence(case["game"], query, passages, needs_current=case.get("needs_current", False))
        result = answer_evidence.RetrievalResult(case["game"], query, "none", assessment)
        answer = result.answer()
    record = {"query": query, "route": "oracle", "used_cache": False, "web_calls": [],
              "input_passages": case["passages"], "assessment": assessment.to_dict(),
              "response": {"result": answer}, "seconds": round(time.perf_counter() - started, 3),
              # Grade assessed quotes separately from the complete oracle inputs.
              "retrievals": [evidence_text(result.context())], **trace}
    grade_record(record, case)
    record["service_seconds"] = round(max(0.0, record["seconds"] - record["pacing_seconds"]), 3)
    record["grades"].pop("http_ok")
    return record


def run_live(args, manifest, manifest_bytes):
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend/rpgagents/.env", override=True)
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("Missing GROQ_API_KEY")
    from rpgagents.tools import answer_evidence
    pacer = AssessmentPacer(answer_evidence._duration_seconds) if args.pace_assessments else None
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:6]
    run_dir = args.output or ROOT / ".tmp/oracle_evidence" / run_id
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "manifest.json").write_bytes(manifest_bytes)
    report = {"report_kind": "oracle evidence", "started_at": datetime.now(timezone.utc).isoformat(),
              "run_dir": str(run_dir), "manifest_path": str(args.manifest.resolve()),
              "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "scope": SCOPE,
              "model": {"assessor": answer_evidence.ASSESSMENT_MODEL, "renderer": "deterministic source-bound quotes"},
              "pacing": pacing_options(args.pace_assessments),
              "cases": [], "controls": [], "execution_complete": False}
    print(SCOPE, flush=True)
    print(f"Oracle evaluation directory: {run_dir}", flush=True)
    try:
        for case in select_cases(manifest, args.case):
            row = {**case, "requests": []}
            report["cases"].append(row)
            for query in case["queries"]:
                started = time.perf_counter()
                try:
                    record = evaluate_case(case, query, pacer=pacer)
                except AssessmentPacingStopped as exc:
                    record = pacing_stopped_record(query, exc)
                    record["seconds"] = round(time.perf_counter() - started, 3)
                    record["service_seconds"] = round(max(0.0, record["seconds"] - record["pacing_seconds"]), 3)
                    grade_record(record, case)
                    record["grades"].pop("http_ok")
                    row["requests"].append(record)
                    raise
                row["requests"].append(record)
                outcome = "UNAVAILABLE" if record["assessment"].get("error") else "COMPLETE" if record["assessment"]["complete"] else "INCOMPLETE"
                print(f"ORACLE {case['id']}: {outcome} (keyword grades provisional; output awaits review)", flush=True)
                save_report(report, run_dir)
        report["execution_complete"] = True
    finally:
        if pacer:
            report["pacing"] = pacer.to_dict()
            report["stop_reason"] = pacer.stop_reason
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["manifest_unchanged"] = manifest_bytes == args.manifest.read_bytes()
        save_report(report, run_dir)
        print(json.dumps(report["summary"], indent=2), flush=True)
        print(f"REPORT {run_dir / 'report.json'}", flush=True)
    # Exit 0 means only smoke checks passed, never human-reviewed accuracy.
    records = [r for c in report["cases"] for r in c["requests"]]
    return 0 if report["execution_complete"] and report["manifest_unchanged"] and records and all(
        not r["assessment"].get("error") and r["assessment"]["complete"]
        and r["grades"]["answer"]["complete"] and r["grades"]["citation_in_context"] for r in records) else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Call the real Groq assessor, save full traces and empty output-review fields")
    parser.add_argument("--list", action="store_true", help="List local cases with no external I/O")
    parser.add_argument("--dry-run", action="store_true", help="Validate local inputs and show the maximum call count without external I/O")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="Separate reviewed oracle manifest; input is never changed")
    parser.add_argument("--case", action="append", help="Select a case ID; repeat for more")
    parser.add_argument("--output", type=Path, help="New report directory for a live run; must not already exist")
    parser.add_argument("--pace-assessments", action="store_true", help="Opt in to observed-quota pacing, bounded to 120s; latency still includes pacing")
    args = parser.parse_args(argv)
    try:
        manifest, payload = load_manifest(args.manifest)
        validate_oracle_manifest(manifest)
        cases = select_cases(manifest, args.case)
        if args.dry_run:
            print(json.dumps({"scope": SCOPE, "manifest": str(args.manifest.resolve()),
                              "manifest_sha256": hashlib.sha256(payload).hexdigest(), "selected_cases": len(cases),
                              "pacing": pacing_options(args.pace_assessments),
                              "maximum_assessment_calls": sum(len(c["queries"]) for c in cases),
                              "cases": cases}, ensure_ascii=False, indent=2))
            return 0
        if args.list or not args.live:
            print(SCOPE)
            for case in cases:
                print(f"{case['id']}: {case['game']} [{len(case['queries'])} oracle assessment(s)]")
            return 0
        return run_live(args, manifest, payload)
    except Exception as exc:
        print(f"Oracle evaluation stopped: {exc}" if isinstance(exc, (ValueError, FileNotFoundError))
              else f"Oracle evaluation stopped: {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
