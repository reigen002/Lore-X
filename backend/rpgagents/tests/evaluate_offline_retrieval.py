"""Local-only, authored-fixture retrieval comparison; no generation or paid APIs.

python backend/rpgagents/tests/evaluate_offline_retrieval.py --output docs/offline_retrieval_results.json

Each mode runs in a fresh subprocess against temporary stores. Results are ranking
measurements on fictional prose, not factual validation or production-scale proof.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata as package_metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = Path(__file__).with_name("retrieval_benchmark.json")
MODES = ("main_vector_l2", "bm25", "hybrid", "hybrid_rerank")
MODEL_NAMES = {"embedding": "sentence-transformers/all-MiniLM-L6-v2",
               "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2"}


def ranking_metrics(ranking, qrels):
    """Binary recall/MRR (grade >=1), exponential-gain NDCG; no-positive is invalid."""
    if not qrels or any(type(grade) is not int or grade not in (1, 2, 3) for grade in qrels.values()):
        raise ValueError("qrels require positive integer relevance grades 1..3")
    if len(ranking) != len(set(ranking)):
        raise ValueError("ranking contains duplicate document IDs")
    relevant = set(qrels)
    dcg = sum((2 ** qrels.get(doc_id, 0) - 1) / math.log2(rank + 2)
              for rank, doc_id in enumerate(ranking[:10]))
    ideal = sum((2 ** grade - 1) / math.log2(rank + 2)
                for rank, grade in enumerate(sorted(qrels.values(), reverse=True)[:10]))
    return {"recall_at_5": len(set(ranking[:5]) & relevant) / len(relevant),
            "recall_at_10": len(set(ranking[:10]) & relevant) / len(relevant),
            "mrr_at_10": next((1 / rank for rank, doc_id in enumerate(ranking[:10], 1)
                               if doc_id in relevant), 0.0),
            "ndcg_at_10": dcg / ideal}


def deduplicate_documents(rows):
    """Keep the first occurrence of a document; chunk ranks never inflate recall."""
    return list(dict.fromkeys(row["document_id"] for row in rows))


def validate_benchmark(data):
    documents = data["documents"]
    by_id = {}
    for row in documents:
        doc_id = row["document_id"]
        expected = "doc_" + hashlib.sha256((row["game_id"] + "\n" + row["source"]).encode()).hexdigest()
        if doc_id != expected or doc_id in by_id or not row["text"].strip():
            raise ValueError("duplicate, noncanonical or empty fixture document")
        by_id[doc_id] = row
    seen = set()
    for query in data["queries"]:
        if query["id"] in seen or not query["query"].strip():
            raise ValueError("duplicate or empty query")
        seen.add(query["id"])
        ranking_metrics([], query["qrels"])
        for doc_id in query["qrels"]:
            if doc_id not in by_id or by_id[doc_id]["game_id"] != query["game_id"]:
                raise ValueError("qrels reference an unknown or different-namespace document")
    if not documents or not seen:
        raise ValueError("empty benchmark")
    return data


def load_benchmark(path):
    return validate_benchmark(json.loads(Path(path).read_text(encoding="utf-8")))


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lower = math.floor(position)
    return values[lower] + (values[math.ceil(position)] - values[lower]) * (position - lower)


def dependency_versions():
    result = {}
    for name in ("chromadb", "sentence-transformers", "transformers", "torch", "numpy", "psutil", "rank-bm25"):
        try:
            result[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            result[name] = None
    return result


def sample_process_rss(pid):
    """Resident bytes, including native/model allocations; no optional dependency."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
                "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        handle = kernel.OpenProcess(0x0400 | 0x0010, False, pid)
        if not handle:
            raise OSError(ctypes.get_last_error(), "OpenProcess")
        try:
            counters = MemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo")
            return int(counters.WorkingSetSize)
        finally:
            kernel.CloseHandle(handle)
    # Linux's resident page count includes native allocations too.
    statm = Path(f"/proc/{pid}/statm")
    if statm.exists():
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    raise RuntimeError("RSS sampling requires Windows or Linux")


def local_model_manifest(name):
    from huggingface_hub import snapshot_download
    snapshot = Path(snapshot_download(name, local_files_only=True))
    files = {}
    for path in sorted(snapshot.rglob("*")):
        if path.is_file() and path.suffix in (".json", ".safetensors", ".bin", ".txt"):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files[str(path.relative_to(snapshot))] = digest.hexdigest()
    return {"name": name, "snapshot_revision": snapshot.name, "local_path": str(snapshot), "file_sha256": files}


def worker(args):
    """Heavy dependencies stay here so metric tests and --help remain offline/light."""
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[key] = "1"
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(args.seed)
    sys.path.insert(0, str(ROOT / "backend/rpgagents/src"))
    import chromadb
    from rpgagents.tools.document_index import DocumentIndex, canonical_document_id
    from rpgagents.tools.retrieval import CrossEncoderReranker, HybridRetriever, RetrievalConfig
    import numpy as np
    np.random.seed(args.seed)

    class LocalEmbedding:
        def __init__(self):
            self.model = None
            self.load_seconds = 0.0
            self.generated = {}

        def name(self):
            return "authored-fixture-local-minilm"

        def __call__(self, input):
            if self.model is None:
                started = time.perf_counter()
                import torch
                torch.set_num_threads(args.threads)
                torch.manual_seed(args.seed)
                from sentence_transformers import SentenceTransformer
                model = local_model_manifest(MODEL_NAMES["embedding"])
                self.model = SentenceTransformer(model["local_path"], device="cpu", local_files_only=True)
                self.load_seconds = time.perf_counter() - started
            texts = list(input)
            vectors = self.model.encode(texts, normalize_embeddings=False, show_progress_bar=False).tolist()
            self.generated.update(zip(texts, vectors))
            return vectors

        def embed_query(self, input):
            return self(input)

    dataset = load_benchmark(args.dataset)
    games = sorted({row["game_id"] for row in dataset["documents"]})
    store = Path(args.store)
    embedding = LocalEmbedding()
    started = time.perf_counter()
    # Never reopen another process's small HNSW segments. Setup serializes real
    # embeddings, and each mode builds its own index in its own process.
    setup = args.worker == "setup"
    client = (chromadb.PersistentClient(path=str(store / "setup_chroma")) if setup
              else chromadb.EphemeralClient())
    indexes, collections = {}, {}
    index_started = time.perf_counter()
    for game in games:
        name = ("main_" if args.worker == "main_vector_l2" else "managed_") + game
        collection_metadata = {"hnsw:num_threads": args.threads}
        if not name.startswith("main_"):
            collection_metadata["hnsw:space"] = "cosine"
        collections[game] = client.get_or_create_collection(name, embedding_function=embedding,
                                                           metadata=collection_metadata)
        indexes[game] = DocumentIndex(store / (game + ".sqlite3"), collections[game], game)
    if setup:
        # Lifecycle ingestion computes each real document embedding once. Preserve
        # those exact vectors alongside active registry records for all modes.
        for row in dataset["documents"]:
            actual = indexes[row["game_id"]].upsert(row["source"], row["text"])
            if actual != row["document_id"] or actual != canonical_document_id(row["game_id"], row["source"]):
                raise ValueError("fixture identity disagrees with lifecycle canonical identity")
        prepared = {game: [{**row, "embedding": embedding.generated[row["text"]]}
                           for row in indexes[game].records()] for game in games}
        prepared_path = store / "prepared_embeddings.json"
        prepared_path.write_text(json.dumps(prepared), encoding="utf-8")
        return {"indexing_seconds": time.perf_counter() - started,
                "embedding_model_load_seconds": embedding.load_seconds,
                "documents": len(dataset["documents"]),
                "chunks": sum(collection.count() for collection in collections.values()),
                "collection_metadata": {game: collection.metadata for game, collection in collections.items()},
                "prepared_embedding_sha256": hashlib.sha256(prepared_path.read_bytes()).hexdigest(),
                "models": {kind: local_model_manifest(name) for kind, name in MODEL_NAMES.items()}}

    prepared = json.loads((store / "prepared_embeddings.json").read_text(encoding="utf-8"))
    for game, rows in prepared.items():
        collections[game].upsert(ids=[row["id"] for row in rows],
            documents=[row["text"] for row in rows], metadatas=[row["metadata"] for row in rows],
            embeddings=[row["embedding"] for row in rows])
    mode_index_seconds = time.perf_counter() - index_started
    reranker = None
    reranker_init = 0.0
    reranker_first_call = 0.0
    if args.worker == "hybrid_rerank":
        import torch
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        began = time.perf_counter()
        reranker = CrossEncoderReranker(model_name=local_model_manifest(MODEL_NAMES["reranker"])["local_path"],
                                       local_files_only=True, timeout_seconds=120)
        reranker_init = time.perf_counter() - began
        began = time.perf_counter()
        first = dataset["queries"][0]
        reranker.rerank(first["query"], indexes[first["game_id"]].records()[:1])
        reranker_first_call = time.perf_counter() - began
    config = RetrievalConfig(rerank=args.worker == "hybrid_rerank")
    retrievers = {game: HybridRetriever(collections[game], indexes[game].records, config=config,
                                        reranker=reranker, snapshot_key=indexes[game].snapshot_key) for game in games}
    open_seconds = time.perf_counter() - started

    def search(query):
        game = query["game_id"]
        if args.worker == "main_vector_l2":
            result = collections[game].query(query_texts=[query["query"]], n_results=10,
                                               include=["distances", "metadatas"])
            rows = [{"id": key, "document_id": meta["document_id"], "distance": distance}
                    for key, meta, distance in zip(result["ids"][0], result["metadatas"][0], result["distances"][0])]
            return rows, {"space": "l2", "main_distance_cutoff": 0.45,
                          "cutoff_applied": False, "ranking_only": True}
        retriever = retrievers[game]
        rows = retriever.search(query["query"], mode=args.worker)
        diagnostics = dict(retriever.last_diagnostics)
        if diagnostics.get("dense_error"):
            raise RuntimeError("dense lane failed: " + str(diagnostics["dense_error"]))
        if args.worker == "hybrid_rerank" and (diagnostics.get("rerank_error") or not diagnostics.get("rerank_count")):
            raise RuntimeError("real reranker was not applied: " + str(diagnostics))
        return rows, diagnostics

    # Warm every namespace/query once, including lazy model load and lexical rebuild.
    warmup_started = time.perf_counter()
    for query in dataset["queries"]:
        search(query)
    warmup_seconds = time.perf_counter() - warmup_started
    results = []
    for query in dataset["queries"]:
        latencies, ranking, final_rows, diagnostics = [], None, None, None
        for _ in range(args.repeats):
            began = time.perf_counter()
            rows, diagnostics = search(query)
            latencies.append((time.perf_counter() - began) * 1000)
            ids = deduplicate_documents(rows)
            allowed = {row["document_id"] for row in dataset["documents"] if row["game_id"] == query["game_id"]}
            if any(doc_id not in allowed for doc_id in ids):
                raise ValueError("unknown or cross-namespace retrieved document")
            if ranking is not None and ids != ranking:
                raise ValueError("rankings changed between repeated identical searches")
            ranking, final_rows = ids, rows
        results.append({**query, "ranking": ranking, "ranked_chunks": final_rows,
                        "metrics": ranking_metrics(ranking, query["qrels"]),
                        "latencies_ms": latencies, "diagnostics": diagnostics})
    latency = [value for row in results for value in row["latencies_ms"]]
    metrics = {key: statistics.mean(row["metrics"][key] for row in results) for key in results[0]["metrics"]}
    return {"mode": args.worker, "config": vars(config), "metric_query_denominator": len(results),
            "positive_qrel_denominator": sum(len(row["qrels"]) for row in results), "macro_metrics": metrics,
            "latency_ms": {"p50": percentile(latency, .5), "p95": percentile(latency, .95),
                           "samples": len(latency), "warmup_excluded": True},
            "cold_costs": {"open_and_reranker_init_seconds": open_seconds,
                           "mode_index_construction_seconds": mode_index_seconds,
                           "reranker_constructor_seconds": reranker_init,
                           "reranker_first_call_load_and_one_pair_seconds": reranker_first_call,
                           "embedding_model_load_seconds": embedding.load_seconds,
                           "all_query_warmup_seconds": warmup_seconds}, "queries": results}


def run_isolated(args, stage, store):
    output = store / (stage + ".json")
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", stage,
               "--worker-output", str(output), "--store", str(store), "--dataset", str(args.dataset),
               "--repeats", str(args.repeats), "--threads", str(args.threads), "--seed", str(args.seed)]
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
               OPENBLAS_NUM_THREADS=str(args.threads), PYTHONHASHSEED=str(args.seed))
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    # Windows venv python.exe can be a launcher with a separate Python child.
    # The worker reports its own PID before importing Chroma/torch so sampling
    # captures the interpreter and native allocations rather than the launcher.
    handshake = process.stdout.readline()
    try:
        worker_pid = json.loads(handshake)["measurement_pid"]
    except (ValueError, KeyError, TypeError) as error:
        stdout, stderr = process.communicate()
        raise RuntimeError("worker PID handshake failed: " + (handshake + stdout + stderr).decode(errors="replace")[-6000:]) from error
    samples = []
    while process.poll() is None:
        try:
            samples.append(sample_process_rss(worker_pid))
        except OSError:
            pass
        time.sleep(.01)
    stdout, stderr = process.communicate()
    if process.returncode:
        raise RuntimeError(stage + " failed (no model fallback): " + stderr.decode(errors="replace")[-6000:])
    if not samples or max(samples) <= 0:
        raise RuntimeError(stage + " failed: native worker RSS could not be measured")
    result = json.loads(output.read_text(encoding="utf-8"))
    result["process_measurements"] = {"wall_seconds": time.perf_counter() - started,
        "peak_sampled_rss_bytes": max(samples, default=0), "rss_samples": len(samples),
        "rss_sampling_interval_seconds": .01, "includes_child_processes": False,
        "sampled_worker_pid": worker_pid, "launcher_pid": process.pid,
        "definition": "Fresh process resident memory including native allocations; sampled, not an exact OS high-water mark."}
    if stdout.strip():
        result["worker_stdout_tail"] = stdout.decode(errors="replace")[-1000:]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/offline_retrieval_results.json")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--worker", choices=("setup",) + MODES, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--store", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.repeats < 3 or args.threads < 1:
        parser.error("--repeats must be >=3 and --threads >=1")
    dataset = load_benchmark(args.dataset)
    if args.validate_only:
        print(f"Valid authored fixture: {len(dataset['documents'])} documents, {len(dataset['queries'])} queries")
        return 0
    if args.worker:
        print(json.dumps({"measurement_pid": os.getpid()}), flush=True)
        result = worker(args)
        args.worker_output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        return 0
    report = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": {"path": str(args.dataset), "sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                          "provenance": dataset["provenance"], "judgment_policy": dataset["judgment_policy"],
                          "documents": len(dataset["documents"]), "queries": len(dataset["queries"])},
              "scope": "Ranking only on original authored fictional fixtures. Main vector uses default L2 before the 0.45 routing cutoff; no generation, production cache, external APIs or model downloads.",
              "metric_definitions": {"averaging": "Macro mean over all queries; each has positive judgments.",
                  "recall": "Retrieved distinct documents with grade >=1 divided by all positive judged documents for that query.",
                  "mrr_at_10": "Reciprocal rank of first positive document in top10, or zero.",
                  "ndcg_at_10": "DCG using (2**grade-1)/log2(rank+1), divided by ideal top10 DCG."},
              "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (Path(__file__).resolve(), ROOT / "backend/rpgagents/src/rpgagents/tools/document_index.py",
                               ROOT / "backend/rpgagents/src/rpgagents/tools/retrieval.py",
                               ROOT / "backend/rpgagents/src/rpgagents/tools/hybrid_retrieval.py")},
              "limitations": ["Small curated corpus; authored labels are not blind human adjudication.",
                              "Unlisted same-namespace documents are treated as nonrelevant.",
                              "Warm latency excludes model load, indexing and warmup; CPU/filesystem caches remain warm between processes.",
                              "Real corpus embeddings are serialized once after lifecycle ingestion; each mode builds a fresh index from the identical vectors without reopening another process's HNSW segments.",
                              "Sampled RSS can miss brief peaks and includes runtime/library/index overhead.",
                              "No statistical significance, factual answer quality or production-scale claim."],
              "settings": {"repeats": args.repeats, "threads": args.threads, "seed": args.seed,
                           "local_only": True, "device": "cpu", "normalization": False},
              "environment": {"python": sys.version, "platform": platform.platform(),
                              "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                              "dependencies": dependency_versions()}, "modes": {}}
    try:
        with tempfile.TemporaryDirectory(prefix="lorex-offline-retrieval-") as directory:
            store = Path(directory)
            report["setup"] = run_isolated(args, "setup", store)
            for mode in MODES:
                print("Measuring " + mode, flush=True)
                report["modes"][mode] = run_isolated(args, mode, store)
        report["status"] = "complete"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(str(args.output) + ": " + report["status"])
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
