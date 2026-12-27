"""Offline load comparison for the managed registry and lexical snapshot cache."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import chromadb
from chromadb.config import Settings

from evaluate_offline_retrieval import percentile, sample_process_rss
from test_document_index import FixtureEmbedding
from rpgagents.tools.document_index import DocumentIndex
from rpgagents.tools.retrieval import HybridRetriever


def exercise(root, client):
    collection = client.create_collection("fixture", embedding_function=FixtureEmbedding())
    registry = DocumentIndex(root / "index.sqlite3", collection, "fixture")
    for i in range(50):
        text = "\n".join(f"# Room {j}\nIn zone{i}, find relic{20*i+j} near the silver key at gate{j}."
                         for j in range(20))
        registry.upsert(f"zone{i}.txt", text, {"title": f"Zone{i} map"})
    targets = [20 * i + (7 * i % 20) for i in range(50)]
    queries = [f"find relic{i} zone{i // 20} gate{i % 20}" for i in targets]
    report = {"platform": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
              "python": platform.python_version(), "chroma": chromadb.__version__, "documents": 50,
              "chunks": len(registry.records()), "queries_per_cell": len(queries), "runs": []}
    for mode in ("bm25", "hybrid"):
        for workers in (1, 4):
            baseline = None
            for cached in (False, True):
                def request(query):
                    start = perf_counter()
                    retriever = HybridRetriever(collection, registry.records,
                                                snapshot_key=registry.snapshot_key if cached else None)
                    ids = [r["id"] for r in retriever.search(query, mode)]
                    elapsed = (perf_counter() - start) * 1000
                    if not ids or retriever.last_diagnostics["dense_error"]:
                        raise RuntimeError("Missing or degraded results")
                    return ids, elapsed, retriever.last_diagnostics["snapshot_cache_hit"]

                request(queries[0])  # Exclude initial construction and Chroma startup.
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    start = perf_counter()
                    results = list(pool.map(request, queries))
                    duration = perf_counter() - start
                ids, times, hits = zip(*results)
                if cached and (baseline != ids or not all(hits)):
                    raise RuntimeError("Ranking divergence or unexpected cache miss")
                baseline = ids
                report["runs"].append({"mode": mode, "workers": workers, "cached": cached,
                    "hits": sum(hits), "p50_ms": round(percentile(times, .50), 3),
                    "p95_ms": round(percentile(times, .95), 3), "qps": round(len(queries) / duration, 2),
                    "rss_after_mib": round(sample_process_rss(os.getpid()) / 2**20, 2)})
    return report


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        db = chromadb.PersistentClient(path=str(Path(folder) / "chroma"),
                                       settings=Settings(anonymized_telemetry=False))
        try:
            print(json.dumps(exercise(Path(folder), db), indent=2))
        finally:
            db._system.stop()
