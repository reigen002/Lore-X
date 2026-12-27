"""Opt-in live /ask tests; --live clears ONLY the three named game collections.

Run from the repository root:
    .venv/Scripts/python.exe backend/rpgagents/tests/test_live_cache_reuse.py --live

Loads backend/rpgagents/.env. Uses real search, embeddings, reranking, and Groq.
Normal unittest discovery skips these tests without network/cache side effects.
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import unittest
from datetime import datetime, timezone
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
CASES = (
    {
        "game": "gta vice city",
        "query": "What is the PC cheat code for full health?",
        "paraphrase": "Which cheat restores all my health in the PC version?",
        "facts": {"health code is ASPIRINE": r"\baspirine\b"},
        "reference": "https://www.gtabase.com/gta-vice-city/gta-vice-city-cheats-pc-definitive-edition",
    },
    {
        "game": "valorant",
        "query": "How many seconds does it take to fully defuse the Spike, and when is the halfway checkpoint?",
        "paraphrase": "What is the total Spike defusal time and how long until half the defuse is saved?",
        "facts": {
            "full defuse takes 7 seconds": r"\b(?:7|seven)[ -]+seconds?\b",
            "halfway takes 3.5 seconds": r"\b(?:3\.5|three and a half)[ -]+seconds?\b",
        },
        "reference": "https://www.gamerevolution.com/guides/655332-valorant-how-long-take-defuse-spike",
    },
    {
        "game": "red dead redemption 2",
        "query": "Where can I find the wild white Arabian horse in story mode?",
        "paraphrase": "In the single-player campaign, where does the white Arabian spawn in the wild?",
        "facts": {
            # Guides also use "White Wild Arabian" for this same horse.
            "white Arabian": r"\bwhite\s+(?:wild\s+)?arabian\b",
            "Lake Isabella": r"\blake\s+isabella\b",
        },
        "reference": "https://www.gtabase.com/red-dead-redemption-2/horses/white-arabian-horse",
    },
)


def collection_name(game):
    return "game_" + game.replace(" ", "_")


def fact_checks(text, facts):
    # Check prose, not a lucky keyword in a citation URL. This is a targeted
    # factual smoke check; the saved full answers still need human review.
    prose = re.sub(r"https?://\S+", "", text).replace("*", "").replace("`", "")
    return {label: bool(re.search(pattern, prose, re.I)) for label, pattern in facts.items()}


class RequestLogs(logging.Handler):
    def __init__(self, entries):
        super().__init__()
        self.entries = entries

    def emit(self, record):
        if record.name.startswith("rpgagents."):
            self.entries.append(record.getMessage())


class LiveCacheReuseTests(unittest.TestCase):
    enabled = False
    report_path = ROOT / ".tmp" / "multi_game_cache_reuse.json"

    @classmethod
    def setUpClass(cls):
        if not cls.enabled:
            raise unittest.SkipTest("Opt-in: run this file with --live (clears three game collections)")

        from dotenv import load_dotenv

        load_dotenv(ROOT / "backend/rpgagents/.env", override=True)
        missing = [key for key in ("SERPER_API_KEY", "GROQ_API_KEY") if not os.getenv(key)]
        if missing:
            raise RuntimeError("Missing backend .env credentials: " + ", ".join(missing))
        for case in CASES:
            raw = ROOT / "backend/rpgagents/data/raw" / case["game"].replace(" ", "_")
            if list(raw.glob("*.txt")):
                raise RuntimeError(f"Local auto-ingest files would defeat an empty-cache test: {raw}")

        import chromadb
        from fastapi.testclient import TestClient
        from rpgagents.api import app
        from rpgagents.chroma_path import get_chroma_db_path

        cls.db = chromadb.PersistentClient(path=get_chroma_db_path())
        cls.client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000))
        cls.addClassCleanup(cls.client.close)
        targets = {collection_name(case["game"]) for case in CASES}
        cls.other_before = cls.other_fingerprints(targets)
        cls.report = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "cache_path": get_chroma_db_path(),
            "endpoint": "POST /ask via FastAPI TestClient",
            "real_services": ["web search", "Chroma", "embeddings", "reranker", "Groq"],
            "reset": [],
            "cases": [],
        }
        cls.addClassCleanup(cls.finish_report)
        for name in sorted(targets):
            before = cls.snapshot(name)
            if name in {c.name for c in cls.db.list_collections()}:
                cls.db.delete_collection(name)
            after = cls.snapshot(name)
            cls.report["reset"].append({"collection": name, "before": len(before), "after": len(after)})
            if after:
                raise AssertionError(f"Collection was not emptied: {name}")
        cls.save_report()
        print(f"\nReset target collections; cache: {get_chroma_db_path()}", flush=True)

    @classmethod
    def snapshot(cls, name):
        if name not in {c.name for c in cls.db.list_collections()}:
            return []
        data = cls.db.get_collection(name).get(include=["documents", "metadatas"])
        return sorted(
            [{"id": chunk_id, "document": doc, "metadata": meta}
             for chunk_id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])],
            key=lambda row: row["id"],
        )

    @classmethod
    def other_fingerprints(cls, targets):
        return {
            c.name: hashlib.sha256(json.dumps(cls.snapshot(c.name), sort_keys=True).encode()).hexdigest()
            for c in cls.db.list_collections() if c.name not in targets
        }

    @classmethod
    def save_report(cls):
        cls.report_path.parent.mkdir(parents=True, exist_ok=True)
        cls.report_path.write_text(json.dumps(cls.report, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def finish_report(cls):
        targets = {collection_name(case["game"]) for case in CASES}
        cls.report["unrelated_collections_unchanged"] = cls.other_before == cls.other_fingerprints(targets)
        cls.report["finished_at"] = datetime.now(timezone.utc).isoformat()
        cls.save_report()
        print(f"\nReport: {cls.report_path}", flush=True)
        if not cls.report["unrelated_collections_unchanged"]:
            raise AssertionError("An unrelated collection changed during the live suite")

    def request(self, game, query):
        from rpgagents.tools.game_search_tool import GameSearchTool
        from rpgagents.tools.web_search_tool import WebSearchTool
        from rpgagents.tools import answer_evidence

        record = {"query": query, "web_calls": [], "retrievals": [], "reranking": [], "assessments": [], "assessment_calls": [], "logs": []}
        original_web = WebSearchTool.search
        original_search = GameSearchTool.search
        original_rank = GameSearchTool._rerank_scores
        original_assess = answer_evidence._request_assessment

        def web_spy(tool, game_name, query):
            event = {"game": game_name, "query": query}
            record["web_calls"].append(event)
            results = original_web(tool, game_name, query)
            event["results"] = results
            return results

        def retrieval_spy(tool, game_name, query):
            result = original_search(tool, game_name, query)
            record["retrievals"].append(result.context())
            record["route"] = result.route
            record["assessments"].append(result.assessment.to_dict())
            return result

        def assessment_spy(game_name, query, passages):
            event = {"game": game_name, "query": query, "passage_count": len(passages)}
            record["assessment_calls"].append(event)
            try:
                response = original_assess(game_name, query, passages)
                event["response"] = response
                return response
            except Exception as exc:
                event["error"] = type(exc).__name__
                raise

        def rank_spy(query, passages):
            scores = original_rank(query, passages)
            record["reranking"].append({"query": query, "passages": passages, "scores": scores})
            return scores

        handler = RequestLogs(record["logs"])
        logging.getLogger().addHandler(handler)
        started = time.perf_counter()
        print(f"\n{game}: {query}", flush=True)
        try:
            # Observers only: all original implementations execute unchanged.
            with patch.object(WebSearchTool, "search", web_spy), patch.object(
                GameSearchTool, "search", retrieval_spy
            ), patch.dict("os.environ", {"RETRIEVAL_RERANK": "1"}), patch.object(
                GameSearchTool, "_rerank_scores", staticmethod(rank_spy)
            ), patch.object(
                answer_evidence, "_request_assessment", assessment_spy
            ):
                response = self.client.post("/ask", json={"game_name": game, "query": query})
            record["http_status"] = response.status_code
            record["response"] = response.json()
        finally:
            logging.getLogger().removeHandler(handler)
        record["seconds"] = round(time.perf_counter() - started, 2)
        record["used_cache"] = record.get("route") == "cache"
        record["llm_formatted"] = False
        print(f"  HTTP {record['http_status']}; web={len(record['web_calls'])}; "
              f"cache={record['used_cache']}; {record['seconds']}s", flush=True)
        return record

    def run_case(self, case):
        name = collection_name(case["game"])
        before = self.snapshot(name)
        self.assertEqual(before, [], f"{name} must start empty")
        result = {**case, "collection": name, "chunks_before": 0, "requests": []}
        self.report["cases"].append(result)
        try:
            first = self.request(case["game"], case["query"])
            result["requests"].append(first)
            after_first = self.snapshot(name)
            first["chunks_after"] = len(after_first)
            result["indexed_chunks"] = after_first
            self.save_report()
            second = self.request(case["game"], case["paraphrase"])
            result["requests"].append(second)
            after_second = self.snapshot(name)
            second["chunks_after"] = len(after_second)

            checks = {
                "first_request_used_web": bool(first["web_calls"]) and not first["used_cache"],
                "first_request_populated_cache": bool(after_first),
                "paraphrase_used_cache_without_web": second["used_cache"] and not second["web_calls"],
                "paraphrase_used_real_reranker": bool(second["reranking"]),
                "paraphrase_did_not_change_chunks": after_first == after_second,
                "all_chunks_belong_to_game": bool(after_first) and all(
                    row["metadata"].get("game_id") == case["game"].replace(" ", "_") for row in after_first
                ),
            }
            for label, request in (("first", first), ("paraphrase", second)):
                answer = request["response"].get("result", "")
                context = "\n".join(request["retrievals"])
                checks[f"{label}_http_200"] = request["http_status"] == 200
                checks[f"{label}_evidence_assessed"] = bool(request["assessment_calls"])
                for kind, text in (("retrieval", context), ("answer", answer)):
                    for fact, present in fact_checks(text, case["facts"]).items():
                        checks[f"{label}_{kind}: {fact}"] = present
                citations = re.findall(r"https?://[^\s<>]+", answer)
                checks[f"{label}_citation_grounded_in_context"] = bool(citations) and all(
                    url.rstrip(".,;:)]}") in context for url in citations
                )
            result["checks"] = checks
            result["passed"] = all(checks.values())
            for check, passed in checks.items():
                with self.subTest(game=case["game"], check=check):
                    self.assertTrue(passed, check)
        finally:
            self.save_report()

    def test_gta_vice_city(self):
        self.run_case(CASES[0])

    def test_valorant(self):
        self.run_case(CASES[1])

    def test_red_dead_redemption_2(self):
        self.run_case(CASES[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Clear the three game collections and call live services")
    parser.add_argument("--report", type=Path, default=LiveCacheReuseTests.report_path)
    args = parser.parse_args()
    LiveCacheReuseTests.enabled = args.live
    LiveCacheReuseTests.report_path = args.report.resolve()
    unittest.main(argv=[sys.argv[0]], verbosity=2)
