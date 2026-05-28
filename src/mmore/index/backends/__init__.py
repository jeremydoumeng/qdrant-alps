"""
Backend factory for the mmore vector store.

Usage::

    from mmore.index.backends import get_backend

    backend = get_backend(db_config, dense_dim=768,
                          dense_model_config={...},
                          sparse_model_config={...})

When ``db_config.backend == "qdrant"`` the factory wraps the Qdrant backend
in a :class:`FallbackBackend` that automatically reverts to Milvus if anything
goes wrong, so callers never need to handle backend failures explicitly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .base import VectorBackend


def get_backend(db_config: Any) -> "VectorBackend":
    """
    Construct and return the appropriate :class:`VectorBackend` for *db_config*.

    Parameters
    ----------
    db_config:
        An :class:`~mmore.index.indexer.DBConfig` instance.  Only
        ``backend``, ``uri``, and ``name`` are inspected.

    Returns
    -------
    VectorBackend
        A ready-to-use backend (possibly wrapped in a
        :class:`FallbackBackend`).
    """
    from .fallback_backend import FallbackBackend
    from .milvus_backend import MilvusBackend

    if db_config.backend == "milvus":
        return MilvusBackend(uri=db_config.uri, db_name=db_config.name)

    if db_config.backend == "qdrant":
        from .qdrant_backend import QdrantBackend

        def _make_qdrant() -> QdrantBackend:
            return QdrantBackend(uri=db_config.uri)

        def _make_milvus() -> MilvusBackend:
            # Guard: milvus-lite is x86_64-only.  If it's not available we
            # raise a clear error rather than letting MilvusClient surface a
            # confusing "milvus_lite not found" traceback.
            try:
                import milvus_lite  # noqa: F401
            except ImportError:
                raise RuntimeError(
                    "Qdrant backend failed and milvus-lite is not installed "
                    "(expected on ARM64).  No fallback available.  "
                    "Check your Qdrant installation or install mmore[index] "
                    "on an x86_64 host."
                )
            # MilvusClient requires the URI to end in .db for local mode.
            milvus_uri = db_config.uri.rstrip("/") + "_fallback.db"
            return MilvusBackend(uri=milvus_uri, db_name=db_config.name)

        return FallbackBackend(
            primary_factory=_make_qdrant,
            secondary_factory=_make_milvus,
            primary_name="Qdrant",
            secondary_name="Milvus",
        )

    raise ValueError(
        f"Unknown vector backend {db_config.backend!r}. "
        "Valid values are 'milvus' (default) and 'qdrant'."
    )
