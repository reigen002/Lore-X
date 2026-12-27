"""Compare original shorthand to the production query planner with frozen, judged game documents."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

from evaluate_offline_retrieval import load_benchmark, local_model_manifest, MODEL_NAMES, ranking_metrics

SHORTHAND = {
    'minecraft_enchanting': 'enchant table craft mats how many each',
    'minecraft_portal': 'nether portal min obsidian no corners',
    'terraria_hardmode': 'what boss to kill for hardmode normal world',
    'terraria_tinkerer': 'beat goblin army where bound tinkerer standard world',
    'terraria_nights_edge': "pc corruption night's edge 4 swords + craft where",
    'stardew_backpack': '1st bag upgrade price + total slots',
    'stardew_watering': 'clint copper watering can gold + mats',
    'stardew_pendant': 'mermaid pendant who sells how much what weather',
    'skyrim_golden_claw': 'arvel swift golden claw where get it',
    'skyrim_transmute': 'guaranteed transmute ore spell book where',
    'elden_respec': 'respec stats who + item per reset',
    'elden_torrent': 'torrent summon item name who gives it',
    'elden_moonveil': 'base game moonveil 1h str dex int reqs',
    'hollow_mantis': 'mantis claw where',
    'hollow_crystal': 'crystal heart super dash where',
    'hollow_shade': 'shade cloak where + brand to enter',
    'hades_titan_blood': 'hades 1 first fury kill bounty per weapon what resource',
    'hades_diamond': 'hades 1 which boss drops diamond bounty',
    'cs2_defuse': 'bomb defuse time kit vs no kit',
    'cs2_bomb_timer': 'comp c4 seconds from plant to boom',
    'ac3_protagonist': 'ac3 main historical protag who',
    'ac3_original_typo': 'main char who',
}


def evaluate(dataset, directory):
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OTEL_SDK_DISABLED="true",
                      LORE_X_RUNTIME_DIR=str(directory), LORE_X_QUERY_REWRITE="0",
                      RETRIEVAL_VECTOR_LIMIT="30", RETRIEVAL_LEXICAL_LIMIT="30",
                      RETRIEVAL_FUSED_LIMIT="40", RETRIEVAL_RRF_K="60",
                      ANONYMIZED_TELEMETRY="False", HF_HUB_DISABLE_PROGRESS_BARS="1")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    import torch
    from rpgagents.tools.game_search_tool import GameSearchTool
    from rpgagents.tools.query_plan import plan_query
    from rpgagents.tools.search_pipeline import SearchTrace

    torch.set_num_threads(2)
    torch.manual_seed(1729)
    data = load_benchmark(dataset)
    if set(SHORTHAND) != {q["id"] for q in data["queries"]}:
        raise ValueError("Expected the frozen 22-query real-game retrieval pool")
    model = local_model_manifest(MODEL_NAMES["embedding"])
    tool = GameSearchTool.model_construct()
    tool._chroma_client = chromadb.EphemeralClient()
    tool._embeddings = SentenceTransformerEmbeddingFunction(
        model_name=model["local_path"], device="cpu", local_files_only=True)
    tool._registry_path = str(directory / "registry.sqlite3")
    for doc in data["documents"]:
        key = tool._document_index(doc["game_id"]).upsert(doc["source"], doc["text"])
        if key != doc["document_id"]:
            raise RuntimeError("Document ID mismatch")

    def measure(game, plan, qrels):
        start = time.perf_counter()
        rows = tool._retrieve(game, plan, "hybrid", True, SearchTrace())
        ms = (time.perf_counter() - start) * 1000
        diagnostics = rows["retrieval"]
        for run in (diagnostics, diagnostics.get("variant_retrieval", {})):
            if run.get("dense_error") or run.get("variant_error"):
                raise RuntimeError("Degraded retrieval during benchmark")
        ranking = list(dict.fromkeys(m["document_id"] for m in rows["metadatas"][0]))[:10]
        return dict(ranking_metrics(ranking, qrels), latency_ms=ms)

    rows = []
    for i, query in enumerate(data["queries"]):
        game = query["game_id"]
        text = SHORTHAND[query["id"]]
        planned = plan_query(game, text)
        if planned.clarification or planned.rewrite_calls:
            raise RuntimeError("Expected an offline retrieval plan")
        plans = {"original": replace(planned, variants=(text,)), "planned": planned}
        row = {"id": query["id"], "variants": len(planned.variants)}
        # Warm the snapshot, then alternate first position to reduce ordering bias.
        measure(game, plans["original"], query["qrels"])
        for name in plans if i % 2 else reversed(plans):
            row[name] = measure(game, plans[name], query["qrels"])
        rows.append(row)
    report = {"dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
              "model": model["name"], "revision": model["snapshot_revision"], "cpu_threads": 2,
              "games": len({q["game_id"] for q in data["queries"]}), "documents": len(data["documents"]),
              "queries": len(rows), "expanded": sum(row["variants"] > 1 for row in rows)}
    for name in ("original", "planned"):
        report[name] = {metric: round(statistics.mean(row[name][metric] for row in rows), 6)
                        for metric in rows[0][name] if metric != "latency_ms"}
        report[name]["median_ms"] = round(statistics.median(row[name]["latency_ms"] for row in rows), 2)
    return {"summary": report, "pairs": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        results = evaluate(args.dataset, Path(scratch))
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"], indent=2))
