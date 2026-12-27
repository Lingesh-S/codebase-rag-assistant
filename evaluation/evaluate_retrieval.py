# evaluation/evaluate_retrieval.py
#
# Measures retrieval quality on a labelled question set, for each retrieval strategy.
#
#   python -m evaluation.evaluate_retrieval
#   python -m evaluation.evaluate_retrieval --embedding-model jinaai/jina-embeddings-v2-base-code
#   python -m evaluation.evaluate_retrieval --no-rerank --min-hit1 0.95 --min-mrr 0.975    # fails below the floors
#   python -m evaluation.evaluate_retrieval --store qdrant    # needs Qdrant running, or --qdrant-url :memory:

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embeddings.embedder import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANK_MODEL, get_embedding_model, get_reranker  # noqa: E402
from rag_pipeline.pipeline import VECTOR_STORES, RAGPipeline, RAGSettings  # noqa: E402

CONFIGS = [
    ("dense", "dense", False),
    ("bm25", "bm25", False),
    ("hybrid", "hybrid", False),
    ("hybrid + rerank", "hybrid", True),
]
CUTOFFS = (1, 3, 5)


def first_hit_rank(sources: list[str], expected: list[str]) -> int | None:
    return next((rank for rank, source in enumerate(sources, 1) if source in expected), None)


def evaluate(rag: RAGPipeline, cases: list[dict], mode: str, rerank: bool, k: int = 10) -> dict:
    rag.settings.retrieval_mode = mode
    hits = dict.fromkeys(CUTOFFS, 0)
    reciprocal_ranks = 0.0
    misses = []
    started = time.perf_counter()
    for case in cases:
        results = rag.retrieve(case["question"], k=k, rerank=rerank)
        rank = first_hit_rank([r.metadata["source"] for r in results], case["expected_sources"])
        if rank is None:
            misses.append(case["question"])
            continue
        reciprocal_ranks += 1 / rank
        for cutoff in CUTOFFS:
            hits[cutoff] += rank <= cutoff
    n = len(cases)
    return {
        **{f"hit@{c}": hits[c] / n for c in CUTOFFS},
        "mrr": reciprocal_ranks / n,
        "ms_per_query": 1000 * (time.perf_counter() - started) / n,
        "misses": misses,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Compare retrieval strategies on a labelled question set.")
    parser.add_argument("--codebase", default=str(ROOT / "sample_codebase"))
    parser.add_argument("--golden", default=str(ROOT / "evaluation" / "golden_set.json"))
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--chunk-size", type=int, default=RAGSettings.chunk_size)
    parser.add_argument("--store", choices=VECTOR_STORES, default="chroma")
    parser.add_argument("--qdrant-url", default=None, help="default: QDRANT_URL or http://127.0.0.1:6333")
    parser.add_argument("--no-rerank", action="store_true", help="skip the configuration that needs the reranker")
    parser.add_argument("--min-hit1", type=float, default=None, help="fail when hybrid hit@1 is lower")
    parser.add_argument("--min-mrr", type=float, default=None, help="fail when hybrid MRR is lower")
    args = parser.parse_args(argv)

    cases = json.loads(Path(args.golden).read_text(encoding="utf-8"))
    settings = RAGSettings(
        persist_dir=None,
        embedding_model=args.embedding_model,
        rerank_model=args.rerank_model,
        chunk_size=args.chunk_size,
        vector_store=args.store,
    )
    settings.qdrant_url = args.qdrant_url or settings.qdrant_url
    rag = RAGPipeline(
        args.codebase,
        settings,
        collection_name="evaluation",
        embedding=get_embedding_model(args.embedding_model),
        reranker=None if args.no_rerank else get_reranker(args.rerank_model),
    )
    rag.store.reset()  # a Qdrant collection outlives the run, so start from an empty one
    stats = rag.build_knowledge_base()
    print(f"{len(cases)} questions | {stats.total_files} files, {stats.total_chunks} chunks | store: {args.store}")
    print(f"embedding: {args.embedding_model} | reranker: {'none' if args.no_rerank else args.rerank_model}\n")

    print(f"{'config':<17}" + "".join(f"{'hit@' + str(c):>8}" for c in CUTOFFS) + f"{'MRR':>8}{'ms/query':>10}")
    all_misses, results = {}, {}
    for name, mode, rerank in CONFIGS:
        if rerank and args.no_rerank:
            continue
        result = results[name] = evaluate(rag, cases, mode, rerank)
        all_misses[name] = result["misses"]
        print(
            f"{name:<17}"
            + "".join(f"{result[f'hit@{c}']:>8.2f}" for c in CUTOFFS)
            + f"{result['mrr']:>8.3f}{result['ms_per_query']:>10.1f}"
        )

    for name, misses in all_misses.items():
        for question in misses:
            print(f"  missed in top 10 ({name}): {question}")
    if args.store == "qdrant":
        rag.store.client.delete_collection(rag.store.collection_name)

    failed = False
    for label, key, floor in (("hit@1", "hit@1", args.min_hit1), ("MRR", "mrr", args.min_mrr)):
        if floor is not None and results["hybrid"][key] < floor:
            print(f"hybrid {label} is {results['hybrid'][key]:.3f}, below {floor}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
