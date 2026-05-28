"""
FallbackBackend — wraps a primary backend (typically Qdrant) with a
secondary backend (typically Milvus).

Behaviour
---------
* If the primary backend fails **to initialise**, the secondary is used
  immediately and a warning is emitted.
* If the primary backend raises an exception **during any operation**, the
  secondary takes over *permanently* for the rest of the process lifetime
  and a warning is emitted.  The failing operation is retried on the
  secondary for idempotent reads (search, query, has_collection,
  list_collections, describe_models); for state-mutating writes (insert,
  delete, flush, create_collection) the operation is *also* retried so
  that the secondary becomes the authoritative store going forward.

Data-consistency caveat
-----------------------
If a write to the primary partially succeeds before raising, the data
written so far is *not* rolled back.  After fallback, the secondary starts
from an empty state.  Users are warned to re-index their documents if this
occurs.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, TypeVar

from .base import Hit

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

_WARN_HEADER = (
    "\n"
    "╔══════════════════════════════════════════════════════════════╗\n"
    "║  mmore vector-backend WARNING                                ║\n"
    "╚══════════════════════════════════════════════════════════════╝\n"
)


class FallbackBackend:
    """
    Transparent proxy that switches from *primary* to *secondary* on the
    first unrecoverable error.

    Parameters
    ----------
    primary_factory:
        Zero-argument callable that constructs the primary backend.
        Called once during ``__init__``; if it raises, the secondary is
        used straight away.
    secondary_factory:
        Zero-argument callable that constructs the secondary (Milvus)
        backend.  Called lazily on first error or immediately if the
        primary factory fails.
    primary_name / secondary_name:
        Human-readable labels used in warning messages.
    """

    def __init__(
        self,
        primary_factory: Callable[[], Any],
        secondary_factory: Callable[[], Any],
        primary_name: str = "Qdrant",
        secondary_name: str = "Milvus",
    ) -> None:
        self._secondary_factory = secondary_factory
        self._secondary_name = secondary_name
        self._primary_name = primary_name
        self._active: Any = None
        self._on_fallback = False

        try:
            self._active = primary_factory()
            logger.info("Vector backend: using %s", primary_name)
        except Exception as exc:
            self._warn_and_switch(
                operation="initialisation",
                exc=exc,
                partial_write=False,
            )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _warn_and_switch(
        self,
        operation: str,
        exc: Exception,
        partial_write: bool = False,
    ) -> None:
        msg = (
            f"{_WARN_HEADER}"
            f"  {self._primary_name} backend failed during '{operation}': {exc}\n"
            f"  Falling back to {self._secondary_name} for the rest of this session.\n"
        )
        if partial_write:
            msg += (
                "  *** A partial write may have occurred on the primary backend.  ***\n"
                "  *** Please re-index your documents to ensure consistency.       ***\n"
            )
        logger.warning(msg)

        if self._active is None or not self._on_fallback:
            self._active = self._secondary_factory()
            self._on_fallback = True

    def _call(
        self,
        method: str,
        is_write: bool,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Call *method* on the active backend; fall back on exception."""
        if self._on_fallback:
            return getattr(self._active, method)(*args, **kwargs)

        try:
            return getattr(self._active, method)(*args, **kwargs)
        except Exception as exc:
            self._warn_and_switch(
                operation=method,
                exc=exc,
                partial_write=is_write,
            )
            # Retry on the new (secondary) backend.
            return getattr(self._active, method)(*args, **kwargs)

    # ------------------------------------------------------------------ #
    # VectorBackend interface — all calls go through _call()              #
    # ------------------------------------------------------------------ #

    def has_collection(self, name: str) -> bool:
        return self._call("has_collection", False, name)

    def create_collection(
        self,
        name: str,
        dense_dim: int,
        dense_model_config: dict[str, Any],
        sparse_model_config: dict[str, Any],
    ) -> None:
        self._call(
            "create_collection",
            True,
            name,
            dense_dim,
            dense_model_config,
            sparse_model_config,
        )

    def list_collections(self) -> list[str]:
        return self._call("list_collections", False)

    def insert(
        self,
        name: str,
        partition: Optional[str],
        rows: list[dict[str, Any]],
    ) -> int:
        return self._call("insert", True, name, partition, rows)

    def delete(self, name: str, filter: str) -> None:
        self._call("delete", True, name, filter)

    def flush(self, name: str) -> None:
        self._call("flush", True, name)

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
        return self._call(
            "search",
            False,
            name,
            dense_query,
            sparse_query,
            k,
            weight,
            filter,
            partition_names,
        )

    def query(
        self,
        name: str,
        filter: str,
        output_fields: list[str],
        limit: int = 16000,
    ) -> list[dict[str, Any]]:
        return self._call("query", False, name, filter, output_fields, limit)

    def describe_models(self, name: str) -> dict[str, Any]:
        return self._call("describe_models", False, name)

    def close(self) -> None:
        """Release any resources held by the active backend (e.g. file locks)."""
        if hasattr(self._active, "close"):
            self._active.close()
