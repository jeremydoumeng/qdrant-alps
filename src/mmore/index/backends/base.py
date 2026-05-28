"""
VectorBackend protocol — the interface every storage backend must implement.

All backends expose the same surface so that Indexer, Retriever and the index
API never need to import backend-specific types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable


@dataclass
class Hit:
    """A single result returned by :meth:`VectorBackend.search`."""

    id: str
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class VectorBackend(Protocol):
    """Minimal interface shared by all vector storage backends."""

    # ------------------------------------------------------------------ #
    # Collection management                                                #
    # ------------------------------------------------------------------ #

    def has_collection(self, name: str) -> bool:
        """Return True if the named collection exists."""
        ...

    def create_collection(
        self,
        name: str,
        dense_dim: int,
        dense_model_config: dict[str, Any],
        sparse_model_config: dict[str, Any],
    ) -> None:
        """
        Create a collection with the dense + sparse hybrid schema.

        *dense_model_config* and *sparse_model_config* are persisted so that
        :meth:`describe_models` can reconstruct them later.
        """
        ...

    def list_collections(self) -> list[str]:
        """Return names of all collections managed by this backend instance."""
        ...

    # ------------------------------------------------------------------ #
    # Write                                                                #
    # ------------------------------------------------------------------ #

    def insert(
        self,
        name: str,
        partition: Optional[str],
        rows: list[dict[str, Any]],
    ) -> int:
        """
        Insert *rows* into the named collection.

        Each row must contain the keys ``id``, ``document_id``, ``text``,
        ``dense_embedding``, ``sparse_embedding``, and may contain arbitrary
        extra metadata that is stored alongside the vector.

        Returns the number of rows that were successfully inserted.
        """
        ...

    def delete(self, name: str, filter: str) -> None:
        """Delete all points matching the Milvus-style *filter* expression."""
        ...

    def flush(self, name: str) -> None:
        """
        Persist any buffered writes to durable storage.

        Backends that write eagerly (e.g. Qdrant local) may implement this as
        a no-op.
        """
        ...

    # ------------------------------------------------------------------ #
    # Read                                                                 #
    # ------------------------------------------------------------------ #

    def search(
        self,
        name: str,
        dense_query: list[float],
        sparse_query: dict[int, float],
        k: int,
        weight: float = 0.5,
        filter: Optional[str] = None,
        partition_names: Optional[list[str]] = None,
    ) -> list[Hit]:
        """
        Hybrid dense + sparse search returning up to *k* results.

        *weight* controls the dense contribution in [0, 1]:
        ``weight=1`` → dense-only, ``weight=0`` → sparse-only,
        ``weight=0.5`` → equal.  Backends that cannot honour arbitrary
        weights (e.g. Qdrant RRF) document this approximation.

        *filter* is a Milvus-style expression such as
        ``document_id in ["a","b"]`` or ``document_id == 'x'``.

        *partition_names* restricts the search to the given logical
        partitions.  Backends that do not support native partitions
        emulate them via a payload field filter.
        """
        ...

    def query(
        self,
        name: str,
        filter: str,
        output_fields: list[str],
        limit: int = 16000,
    ) -> list[dict[str, Any]]:
        """
        Non-vector lookup: return rows matching *filter*.

        Each returned dict contains at least the keys listed in
        *output_fields*.
        """
        ...

    # ------------------------------------------------------------------ #
    # Metadata                                                             #
    # ------------------------------------------------------------------ #

    def describe_models(self, name: str) -> dict[str, Any]:
        """
        Return the dense and sparse model configs stored at index time.

        Example::

            {
                "dense":  {"model_name": "sentence-transformers/…", "is_multimodal": False},
                "sparse": {"model_name": "naver/splade-…",          "is_multimodal": False},
            }
        """
        ...
