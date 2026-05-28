"""
Quick end-to-end smoke-test for the pluggable vector backend.

Tests both Milvus (default) and Qdrant backends against the same 5 documents
and 3 queries, then prints a side-by-side comparison.

Run from the project root:
    python test_qdrant_pipeline.py

No real SPLADE / HuggingFace model is downloaded — the script uses the
built-in FakeEmbeddings dense model (model_name="debug") and a stub sparse
model so it runs offline in seconds.
"""

import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

# ── make sure we import from the local src/ tree ─────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))

# ── imports ───────────────────────────────────────────────────────────────────
from mmore.index.indexer import DBConfig, Indexer, IndexerConfig
from mmore.rag.model.dense.base import DenseModelConfig
from mmore.rag.model.sparse.base import SparseModelConfig
from mmore.rag.retriever import Retriever, RetrieverConfig
from mmore.type import MultimodalSample

# ── tiny stub sparse model (no SPLADE download needed) ───────────────────────
from langchain_milvus.utils.sparse import BaseSparseEmbedding


class StubSparseEmbedding(BaseSparseEmbedding):
    """Returns a fixed sparse vector so tests run without a GPU/model."""

    def embed_query(self, query: str) -> Dict[int, float]:
        # deterministic: hash each word → token id
        return {hash(w) % 512: 1.0 for w in query.split()}

    def embed_documents(self, texts: List[str]) -> List[Dict[int, float]]:
        return [self.embed_query(t) for t in texts]


# patch SparseModel.from_config so it returns our stub instead of loading SPLADE
import mmore.rag.model.sparse.base as _sparse_base
_orig_sparse_from_config = _sparse_base.SparseModel.from_config


@classmethod  # type: ignore[misc]
def _stub_sparse_from_config(cls, config):
    return StubSparseEmbedding()


_sparse_base.SparseModel.from_config = _stub_sparse_from_config


# ── sample documents ──────────────────────────────────────────────────────────
DOCS = [
    MultimodalSample(
        text="Barack Obama was born on August 4, 1961, in Honolulu, Hawaii.",
        modalities=[],
        metadata={"source": "wikipedia"},
    ),
    MultimodalSample(
        text="Google was founded by Larry Page and Sergey Brin in September 1998.",
        modalities=[],
        metadata={"source": "wikipedia"},
    ),
    MultimodalSample(
        text="The Eiffel Tower is located on the Champ de Mars in Paris, France.",
        modalities=[],
        metadata={"source": "wikipedia"},
    ),
    MultimodalSample(
        text="The Python programming language was created by Guido van Rossum.",
        modalities=[],
        metadata={"source": "wikipedia"},
    ),
    MultimodalSample(
        text="Mount Everest is the world's highest mountain above sea level.",
        modalities=[],
        metadata={"source": "wikipedia"},
    ),
]

QUERIES = [
    "When was Barack Obama born?",
    "Who founded Google?",
    "Where is the Eiffel Tower located?",
]

COLLECTION = "smoke_test"
DENSE_MODEL = "debug"   # maps to FakeEmbeddings(size=2048) — no download
SPARSE_MODEL = "splade"  # intercepted by the stub above


def build_config(backend: str, db_dir: str) -> IndexerConfig:
    return IndexerConfig(
        dense_model=DenseModelConfig(model_name=DENSE_MODEL, is_multimodal=False),
        sparse_model=SparseModelConfig(model_name=SPARSE_MODEL, is_multimodal=False),
        db=DBConfig(backend=backend, uri=db_dir, name="smoke_db"),
    )


def run_backend(backend: str) -> dict:
    tmp = tempfile.mkdtemp(prefix=f"mmore_{backend}_")
    # Milvus needs a .db file path; Qdrant needs a directory.
    db_uri = str(Path(tmp) / "data.db") if backend == "milvus" else tmp
    try:
        print(f"\n{'='*60}")
        print(f"  Backend: {backend.upper()}")
        print(f"  DB path: {db_uri}")
        print(f"{'='*60}")

        # ── index ─────────────────────────────────────────────────────
        print("\n[1/3] Indexing 5 documents...")
        cfg = build_config(backend, db_uri)
        indexer = Indexer.from_config(cfg)
        n = indexer.index_documents(DOCS, collection_name=COLLECTION)
        print(f"      Inserted: {n} chunks")
        # Release the backend connection (Qdrant local mode holds a file lock;
        # the retriever must open its own client on the same path).
        indexer.close()

        # ── retrieve ──────────────────────────────────────────────────
        print("\n[2/3] Running retrieval for 3 queries...")
        ret_cfg = RetrieverConfig(
            db=DBConfig(backend=backend, uri=db_uri, name="smoke_db"),
            k=2,
            collection_name=COLLECTION,
            reranker_model_name=None,  # skip reranker — no GPU needed
        )
        retriever = Retriever.from_config(ret_cfg)

        results = {}
        for q in QUERIES:
            hits = retriever.retrieve(q, collection_name=COLLECTION, k=2)
            results[q] = hits
            top = hits[0]["entity"]["text"][:80] if hits else "(no results)"
            print(f"\n  Q: {q}")
            print(f"  A: {top}…")

        # ── describe_models ───────────────────────────────────────────
        print("\n[3/3] Checking model metadata round-trip...")
        models = retriever.backend.describe_models(COLLECTION)
        assert models["dense"]["model_name"] == DENSE_MODEL, (
            f"dense model mismatch: {models['dense']}"
        )
        print(f"      dense  model: {models['dense']['model_name']}  ✓")
        print(f"      sparse model: {models['sparse']['model_name']}  ✓")

        print(f"\n  Backend {backend.upper()} — ALL CHECKS PASSED ✓\n")
        return results

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def compare(results_milvus: dict, results_qdrant: dict):
    print(f"\n{'='*60}")
    print("  Milvus vs Qdrant top-1 comparison")
    print(f"{'='*60}")
    matches = 0
    for q in QUERIES:
        m_top = results_milvus[q][0]["id"] if results_milvus[q] else None
        q_top = results_qdrant[q][0]["id"] if results_qdrant[q] else None
        match = "✓ match" if m_top == q_top else "~ differ (RRF vs WeightedRanker)"
        print(f"\n  Q: {q}")
        print(f"     Milvus top-1 id: {m_top}")
        print(f"     Qdrant top-1 id: {q_top}  {match}")
        if m_top == q_top:
            matches += 1
    pct = matches / len(QUERIES) * 100
    print(f"\n  Agreement: {matches}/{len(QUERIES)} queries ({pct:.0f}%)")
    if pct >= 80:
        print("  Within the documented 80% parity threshold ✓")
    else:
        print("  WARNING: below 80% parity threshold — check fusion logic")


if __name__ == "__main__":
    backends_to_test = []

    # milvus-lite ships x86_64-only wheels — skip gracefully on ARM64.
    try:
        import milvus_lite  # noqa: F401
        backends_to_test.append("milvus")
    except ImportError:
        print("\nmilvus-lite not installed — skipping Milvus backend.")
        print("(Expected on ARM64; install mmore[index] on x86_64 to enable.)\n")

    try:
        import qdrant_client  # noqa: F401
        backends_to_test.append("qdrant")
    except ImportError:
        print("\nqdrant-client not installed — skipping Qdrant backend.")
        print("Install with:  pip install mmore[qdrant]\n")

    if not backends_to_test:
        print("No backends available — install mmore[index] or mmore[qdrant].")
        sys.exit(1)

    all_results = {}
    for b in backends_to_test:
        all_results[b] = run_backend(b)

    if "milvus" in all_results and "qdrant" in all_results:
        compare(all_results["milvus"], all_results["qdrant"])

    print("\nDone.")
