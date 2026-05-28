"""
tests/test_indexer_backends.py

Backend parity, round-trip, and safety tests for the pluggable vector store.

Coverage
--------
* Round-trip (Milvus and Qdrant): has_collection → create_collection →
  insert → search → results contain expected id/text/metadata.
* Schema test: describe_models returns the configs used at creation time.
* Parity test: index 20 docs into both backends, run 5 queries, assert
  top-1 IDs agree for ≥80% of queries.  Sparse RRF vs WeightedRanker
  differences are expected; the 80% threshold is documented accordingly.
* Default-unchanged test: an IndexerConfig without a backend field still
  yields a Milvus backend.
* Missing-dep test: monkeypatching qdrant_client away yields a clear
  ImportError pointing to the extras install.
* FallbackBackend test: on primary failure, the secondary is used and a
  warning is emitted.

All tests use a tiny FakeEmbeddings dense model (dim=8) and hand-crafted
sparse vectors — no real model weights are downloaded.
"""

from __future__ import annotations

import sys
import types
import warnings
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import scipy.sparse

# ---------------------------------------------------------------------------
# Helpers — tiny fake embedding models
# ---------------------------------------------------------------------------

DENSE_DIM = 8
VOCAB_SIZE = 16


def _make_dense(seed: int) -> List[float]:
    """Deterministic unit-normalised dense vector."""
    rng = np.random.default_rng(seed)
    v = rng.random(DENSE_DIM).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-9
    return v.tolist()


def _make_sparse(seed: int) -> scipy.sparse.coo_array:
    """Deterministic sparse vector as a (1, VOCAB_SIZE) coo_array."""
    rng = np.random.default_rng(seed + 1000)
    nnz = rng.integers(2, 5)
    indices = rng.choice(VOCAB_SIZE, size=int(nnz), replace=False)
    values = rng.random(int(nnz)).astype(np.float32)
    row = np.zeros(int(nnz), dtype=np.int32)
    return scipy.sparse.coo_array(
        (values, (row, indices)),
        shape=(1, VOCAB_SIZE),
        dtype=np.float32,
    )


def _make_sparse_dict(seed: int) -> Dict[int, float]:
    coo = _make_sparse(seed)
    return {int(c): float(v) for c, v in zip(coo.col, coo.data)}


def _build_rows(n: int = 20) -> List[Dict[str, Any]]:
    """Build *n* rows suitable for backend.insert().

    sparse_embedding is a Dict[int, float] — the format produced by
    SpladeSparseEmbedding.embed_documents() and accepted by both backends.
    """
    rows = []
    for i in range(n):
        rows.append(
            {
                "id": f"chunk-{i:03d}",
                "document_id": f"doc-{i // 4:02d}",
                "text": f"This is the text of chunk number {i}.",
                "dense_embedding": _make_dense(i),
                "sparse_embedding": _make_sparse_dict(i),
                "chunk_index": i,
                "source": "test",
            }
        )
    return rows


_MODEL_CONFIGS = {
    "dense": {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "is_multimodal": False},
    "sparse": {"model_name": "naver/splade-cocondenser-selfdistil", "is_multimodal": False},
}

COLLECTION = "test_coll"

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def milvus_backend(tmp_path):
    """Return a live MilvusBackend backed by a temp directory.

    Skipped automatically on ARM64 where milvus-lite is not installed.
    """
    pytest.importorskip(
        "milvus_lite",
        reason="milvus-lite not installed (expected on ARM64) — skipping Milvus tests",
    )
    from mmore.index.backends.milvus_backend import MilvusBackend

    uri = str(tmp_path / "milvus.db")
    backend = MilvusBackend(uri=uri, db_name="test_db")
    return backend


@pytest.fixture
def qdrant_backend(tmp_path):
    """Return a live QdrantBackend backed by a temp directory."""
    qdrant_client = pytest.importorskip(
        "qdrant_client",
        reason="qdrant-client is not installed — install with pip install mmore[qdrant]",
    )
    from mmore.index.backends.qdrant_backend import QdrantBackend

    uri = str(tmp_path / "qdrant_data")
    return QdrantBackend(uri=uri)


# ---------------------------------------------------------------------------
# Round-trip tests (run for both backends via parametrisation)
# ---------------------------------------------------------------------------


def _round_trip(backend):
    """Shared round-trip logic executed against any VectorBackend."""
    rows = _build_rows(5)

    # 1. has_collection → False before creation
    assert not backend.has_collection(COLLECTION)

    # 2. create_collection
    backend.create_collection(
        COLLECTION,
        dense_dim=DENSE_DIM,
        dense_model_config=_MODEL_CONFIGS["dense"],
        sparse_model_config=_MODEL_CONFIGS["sparse"],
    )
    assert backend.has_collection(COLLECTION)
    assert COLLECTION in backend.list_collections()

    # 3. insert
    inserted = backend.insert(COLLECTION, partition=None, rows=rows)
    assert inserted == 5

    # 4. search — should return something reasonable
    dense_q = _make_dense(0)
    sparse_q = _make_sparse_dict(0)

    hits = backend.search(
        name=COLLECTION,
        dense_query=dense_q,
        sparse_query=sparse_q,
        k=3,
    )
    assert len(hits) > 0
    top_ids = [h.id for h in hits]
    # The nearest neighbour of chunk-0's own vector should include chunk-0.
    assert "chunk-000" in top_ids, (
        f"Top-3 hits for chunk-000's own vector should contain chunk-000; got {top_ids}"
    )

    # 5. Each hit must have the expected fields.
    for h in hits:
        assert h.id.startswith("chunk-")
        assert isinstance(h.score, float)
        assert "chunk number" in h.text
        assert "source" in h.metadata  # metadata was spread into the row

    # 6. describe_models round-trip
    models = backend.describe_models(COLLECTION)
    assert models["dense"]["model_name"] == _MODEL_CONFIGS["dense"]["model_name"]
    assert models["sparse"]["model_name"] == _MODEL_CONFIGS["sparse"]["model_name"]
    assert models["dense"]["is_multimodal"] is False

    # 7. query by filter
    results = backend.query(COLLECTION, filter='document_id != ""', output_fields=["document_id"])
    assert len(results) == 5
    for r in results:
        assert r.get("document_id", "").startswith("doc-")

    # 8. delete
    backend.delete(COLLECTION, filter="document_id == 'doc-00'")
    remaining = backend.query(
        COLLECTION, filter='document_id != ""', output_fields=["document_id"]
    )
    deleted_doc_chunks = [r for r in remaining if r.get("document_id") == "doc-00"]
    assert len(deleted_doc_chunks) == 0

    # 9. flush — must not raise
    backend.flush(COLLECTION)


def test_round_trip_milvus(milvus_backend):
    _round_trip(milvus_backend)


def test_round_trip_qdrant(qdrant_backend):
    _round_trip(qdrant_backend)


# ---------------------------------------------------------------------------
# Schema test — describe_models is symmetric
# ---------------------------------------------------------------------------


def _schema_test(backend):
    backend.create_collection(
        COLLECTION,
        dense_dim=DENSE_DIM,
        dense_model_config=_MODEL_CONFIGS["dense"],
        sparse_model_config=_MODEL_CONFIGS["sparse"],
    )
    models = backend.describe_models(COLLECTION)
    assert models["dense"] == _MODEL_CONFIGS["dense"]
    assert models["sparse"] == _MODEL_CONFIGS["sparse"]


def test_schema_milvus(milvus_backend):
    _schema_test(milvus_backend)


def test_schema_qdrant(qdrant_backend):
    _schema_test(qdrant_backend)


# ---------------------------------------------------------------------------
# Parity test — both backends agree on top-1 for ≥80% of queries
# ---------------------------------------------------------------------------
# The threshold is set at 80% because Qdrant uses RRF fusion while Milvus uses
# WeightedRanker — their rankings can differ, especially on short document sets.
# For the simple deterministic vectors used here the overlap is typically 100%,
# but we allow 20% slack to accommodate any fusion variance.

PARITY_THRESHOLD = 0.80
N_DOCS = 20
N_QUERIES = 5


def test_parity_milvus_vs_qdrant(milvus_backend, qdrant_backend):
    rows = _build_rows(N_DOCS)

    for backend in (milvus_backend, qdrant_backend):
        backend.create_collection(
            COLLECTION,
            dense_dim=DENSE_DIM,
            dense_model_config=_MODEL_CONFIGS["dense"],
            sparse_model_config=_MODEL_CONFIGS["sparse"],
        )
        backend.insert(COLLECTION, partition=None, rows=rows)

    matches = 0
    for q_idx in range(N_QUERIES):
        dense_q = _make_dense(q_idx + 100)
        sparse_q = _make_sparse_dict(q_idx + 100)

        hits_m = milvus_backend.search(COLLECTION, dense_q, sparse_q, k=1)
        hits_q = qdrant_backend.search(COLLECTION, dense_q, sparse_q, k=1)

        if hits_m and hits_q and hits_m[0].id == hits_q[0].id:
            matches += 1

    pct = matches / N_QUERIES
    assert pct >= PARITY_THRESHOLD, (
        f"Milvus vs Qdrant top-1 agreement: {pct:.0%} < {PARITY_THRESHOLD:.0%} "
        f"({matches}/{N_QUERIES} queries matched). "
        "Qdrant uses RRF fusion while Milvus uses WeightedRanker — some divergence "
        "is expected, but this gap is larger than the documented tolerance."
    )


# ---------------------------------------------------------------------------
# Default-unchanged test — YAML without 'backend' field → Milvus
# ---------------------------------------------------------------------------


def test_default_backend_is_milvus(tmp_path):
    """DBConfig without an explicit backend defaults to 'milvus'.

    The factory returns a MilvusBackend on x86_64; on ARM64 (no milvus-lite)
    we only verify the default field value, not instantiation.
    """
    from mmore.index.indexer import DBConfig

    db_cfg = DBConfig(uri=str(tmp_path / "default.db"), name="default_db")
    assert db_cfg.backend == "milvus"

    # Only instantiate the backend if milvus-lite is available.
    try:
        import milvus_lite  # noqa: F401
    except ImportError:
        pytest.skip("milvus-lite not installed — skipping backend instantiation on ARM64")

    from mmore.index.backends import get_backend
    from mmore.index.backends.milvus_backend import MilvusBackend

    backend = get_backend(db_cfg)
    assert isinstance(backend, MilvusBackend)


# ---------------------------------------------------------------------------
# Missing-dep test — clear ImportError when qdrant_client is not installed
# ---------------------------------------------------------------------------


def test_missing_qdrant_dep_error(tmp_path, monkeypatch):
    """
    When qdrant_client is not installed and backend=qdrant is requested,
    the error message must point to 'pip install mmore[qdrant]'.
    """
    # Remove qdrant_client from sys.modules so the import fails.
    monkeypatch.setitem(sys.modules, "qdrant_client", None)

    # Also remove any sub-modules that may have been cached.
    for key in list(sys.modules.keys()):
        if key.startswith("qdrant_client"):
            monkeypatch.setitem(sys.modules, key, None)

    # Re-import the backend module with the patched sys.modules.
    import importlib

    import mmore.index.backends.qdrant_backend as _qdrant_mod

    importlib.reload(_qdrant_mod)

    with pytest.raises(ImportError, match="pip install mmore\\[qdrant\\]"):
        _qdrant_mod.QdrantBackend(uri=str(tmp_path / "data"))


# ---------------------------------------------------------------------------
# FallbackBackend — primary failure triggers secondary + warning
# ---------------------------------------------------------------------------


def test_fallback_on_init_failure(tmp_path):
    """If the primary backend fails to initialise, the secondary is used.

    Uses a QdrantBackend as the secondary so the test runs on ARM64 too.
    """
    pytest.importorskip(
        "qdrant_client",
        reason="qdrant-client required for the secondary in this test",
    )
    from mmore.index.backends.fallback_backend import FallbackBackend
    from mmore.index.backends.qdrant_backend import QdrantBackend

    calls = {"primary": 0, "secondary": 0}

    def _bad_primary():
        calls["primary"] += 1
        raise RuntimeError("Primary unavailable in this test")

    def _good_secondary():
        calls["secondary"] += 1
        return QdrantBackend(uri=str(tmp_path / "fallback_qdrant"))

    # FallbackBackend emits via logging.warning (not warnings.warn);
    # just verify no exception propagates and the secondary is active.
    fb = FallbackBackend(
        primary_factory=_bad_primary,
        secondary_factory=_good_secondary,
    )

    assert calls["primary"] == 1
    assert calls["secondary"] == 1
    assert fb._on_fallback is True
    assert isinstance(fb._active, QdrantBackend)
    fb.close()


def test_fallback_on_operation_failure(tmp_path):
    """
    If the primary backend raises during an operation, the secondary takes
    over for that call and all subsequent calls, and a warning is logged.

    Uses a QdrantBackend as the secondary so the test runs on ARM64 too.
    """
    pytest.importorskip(
        "qdrant_client",
        reason="qdrant-client required for the secondary in this test",
    )
    from mmore.index.backends.fallback_backend import FallbackBackend
    from mmore.index.backends.qdrant_backend import QdrantBackend

    secondary = QdrantBackend(uri=str(tmp_path / "fallback_op_qdrant"))
    secondary.create_collection(
        COLLECTION,
        dense_dim=DENSE_DIM,
        dense_model_config=_MODEL_CONFIGS["dense"],
        sparse_model_config=_MODEL_CONFIGS["sparse"],
    )

    bad_primary = MagicMock()
    bad_primary.has_collection.side_effect = RuntimeError("disk full")

    fb = FallbackBackend(
        primary_factory=lambda: bad_primary,
        secondary_factory=lambda: secondary,
    )

    import logging

    with patch.object(logging.getLogger("mmore.index.backends.fallback_backend"), "warning") as mock_warn:
        result = fb.has_collection(COLLECTION)

    assert result is True  # secondary knows about the collection
    assert mock_warn.called
    assert fb._on_fallback is True

    # Subsequent calls go directly to secondary — primary is not touched again.
    bad_primary.has_collection.reset_mock()
    fb.has_collection(COLLECTION)
    bad_primary.has_collection.assert_not_called()
    fb.close()
