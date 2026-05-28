"""
Qdrant ColPali storage manager — drop-in replacement for MilvusColpaliManager
that uses Qdrant's native multi-vector support (MaxSim comparator) instead of
manually flattening pages into one-row-per-token.

Why
---
* milvus-lite has no aarch64 wheel — MilvusColpaliManager doesn't run on Alps.
* The Milvus version simulates multi-vectors by inserting each ColPali token
  vector as its own row, then re-fetching them all per candidate page and
  computing MaxSim in Python. That's slow at scale.
* Qdrant 1.10+ supports native multi-vectors with MAX_SIM aggregation; the
  server does the late-interaction scoring, no client-side rerank needed.

Public API mirrors MilvusColpaliManager exactly so swapping is a config change.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, List, Union, cast

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    MultiVectorComparator,
    MultiVectorConfig,
    PointStruct,
    VectorParams,
)
from tqdm import tqdm

logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[QdrantColpaliManager 🧠 -- %(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


# Deterministic UUID namespace for (pdf_path, page_number) -> point id mapping.
_UUID_NS = uuid.NAMESPACE_URL


def _page_id(pdf_path: str, page_number: int) -> str:
    """Stable UUID for a (pdf_path, page_number) pair so re-indexing is idempotent."""
    return str(uuid.uuid5(_UUID_NS, f"{pdf_path}::{page_number}"))


def _to_2d(emb: Any) -> np.ndarray:
    """Coerce an embedding (object array, list of arrays, or 2D array) to (N, D)."""
    if isinstance(emb, np.ndarray) and emb.dtype == object:
        emb = np.stack(cast(Any, emb))
    elif isinstance(emb, list) and len(emb) > 0 and isinstance(emb[0], np.ndarray):
        emb = np.stack(emb)
    elif isinstance(emb, list):
        emb = np.array(emb, dtype=np.float32)

    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr.squeeze(0)
    if arr.ndim != 2:
        raise ValueError(f"Embedding must be 1-D or 2-D, got shape {arr.shape}")
    return arr


class QdrantColpaliManager:
    """
    Native multi-vector Qdrant backend for ColPali. Each PDF page is stored as
    a single point whose vector is the full per-token sequence; Qdrant computes
    MaxSim during search.

    Parameters
    ----------
    db_path:
        Either an HTTP URL (``http://host:port`` — server mode) or a filesystem
        path (local-mode QdrantClient). For Alps GH200, server mode against a
        locally-launched qdrant binary is the path that performs.
    collection_name:
        Qdrant collection name.
    dim:
        Dimension of each per-token vector (128 for vidore/colpali-v1.3).
    metric_type:
        ``"IP"`` (inner product) or ``"COSINE"``. ColPali typically uses IP
        because token vectors are L2-normalised.
    create_collection:
        If True, drop any existing collection of this name and create fresh.
    """

    def __init__(
        self,
        db_path: Union[str, Path] = "./qdrant_data",
        collection_name: str = "pdf_pages",
        dim: int = 128,
        metric_type: str = "IP",
        create_collection: bool = False,
    ):
        self.collection_name = collection_name
        self.dim = dim
        self.metric_type = metric_type
        self.distance = self._distance_from_metric(metric_type)

        uri = str(db_path)
        if uri.startswith("http://") or uri.startswith("https://"):
            logger.info(f"Connecting to Qdrant server at {uri} (prefer_grpc=True)")
            # Use gRPC for inserts: no 32 MB REST payload cap, no JSON
            # NaN/Inf encoding issue, and ~2x faster on large multi-vector
            # batches.
            # timeout=300: ColPali MaxSim over a large multi-vector index
            # (17k+ pages) can take several seconds per query; gRPC's default
            # deadline (~5 s) raises DEADLINE_EXCEEDED. 5 min is generous.
            self.client = QdrantClient(url=uri, prefer_grpc=True, timeout=300)
            self.uri = uri
        else:
            resolved = str(Path(uri).resolve())
            logger.info(f"Connecting to Qdrant local instance at {resolved}")
            self.client = QdrantClient(path=resolved)
            self.uri = resolved

        if create_collection:
            self.create_collection(overwrite=True)
            logger.info(f"Created new collection '{self.collection_name}'")
        elif self.client.collection_exists(self.collection_name):
            logger.info(f"Loaded existing collection '{self.collection_name}'")
        else:
            raise ValueError(
                f"Collection '{self.collection_name}' does not exist. "
                "Use create_collection=True to create it."
            )

    @staticmethod
    def _distance_from_metric(metric_type: str) -> Distance:
        m = metric_type.upper()
        if m == "IP":
            return Distance.DOT
        if m == "COSINE":
            return Distance.COSINE
        if m == "L2":
            return Distance.EUCLID
        raise ValueError(f"Unsupported metric_type: {metric_type!r}")

    def create_collection(self, overwrite: bool = False) -> None:
        """Create a collection with multi-vector schema (MAX_SIM comparator)."""
        if overwrite and self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
            logger.info(f"Dropped existing collection '{self.collection_name}'")

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.dim,
                distance=self.distance,
                multivector_config=MultiVectorConfig(
                    comparator=MultiVectorComparator.MAX_SIM,
                ),
            ),
        )
        logger.info(
            f"Created collection '{self.collection_name}' "
            f"(dim={self.dim}, distance={self.distance.value}, MAX_SIM)"
        )

    def create_index(self) -> bool:
        """No-op for compat with MilvusColpaliManager — Qdrant indexes on insert."""
        return True

    def insert_from_dataframe(
        self,
        df: pd.DataFrame,
        batch_size: int = 4,
    ) -> None:
        """
        Insert each (pdf_path, page_number) page as a single multi-vector point.

        Expected columns: ``pdf_path``, ``page_number``, ``embedding`` (per-page
        N×D array of token vectors).

        Note on batch_size: ColPali pages typically have ~700-1500 token-vectors,
        each 128-dim. JSON-encoded over Qdrant's REST API, that's ~1-2 MB per
        page. Qdrant's default REST payload limit is 32 MB, so batch_size must
        stay small (default 4 leaves headroom for outlier-dense pages).
        """
        required = {"pdf_path", "page_number", "embedding"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing required columns: {missing}")

        logger.info(f"Preparing {len(df)} pages...")

        points: List[PointStruct] = []
        total_tokens = 0
        skipped_empty = 0
        skipped_nan = 0

        import numpy as _np

        for row in tqdm(
            df.itertuples(index=False),
            total=len(df),
            desc="Preparing multivectors",
            ncols=100,
        ):
            emb = _to_2d(getattr(row, "embedding"))

            # Skip empty pages — Qdrant's multi-vector schema requires >=1 vec.
            if emb.shape[0] == 0:
                skipped_empty += 1
                continue

            if emb.shape[1] != self.dim:
                raise ValueError(
                    f"Embedding dim mismatch: row has {emb.shape[1]}, "
                    f"collection expects {self.dim}"
                )

            # Skip pages with NaN/Inf — Qdrant REST chokes on these (JSON has
            # no representation), and they're likely indicative of a bad page
            # anyway. Sanitise here rather than corrupt the index.
            if not _np.isfinite(emb).all():
                skipped_nan += 1
                continue

            pdf_path = str(getattr(row, "pdf_path"))
            page_number = int(getattr(row, "page_number"))

            points.append(
                PointStruct(
                    id=_page_id(pdf_path, page_number),
                    vector=emb.tolist(),  # multi-vector: list[list[float]]
                    payload={
                        "pdf_path": pdf_path,
                        "page_number": page_number,
                        "num_tokens": int(emb.shape[0]),
                    },
                )
            )
            total_tokens += emb.shape[0]

        if skipped_empty or skipped_nan:
            logger.warning(
                "Skipped %d empty pages and %d pages with NaN/Inf embeddings",
                skipped_empty, skipped_nan,
            )

        logger.info(
            f"Upserting {len(points)} pages "
            f"({total_tokens} total token-vectors) in batches of {batch_size}..."
        )

        for i in tqdm(
            range(0, len(points), batch_size),
            desc="Upserting into Qdrant",
            ncols=100,
        ):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )

        logger.info(
            f"✅ Insert complete — {len(points)} pages, {total_tokens} vectors."
        )

    def search_embeddings(
        self,
        query_embeddings: Any,
        top_k: int = 3,
        max_workers: int = 4,  # accepted for interface parity; unused
    ) -> List[dict]:
        """
        Multi-vector query → MAX_SIM scoring server-side → top-k pages.

        ``query_embeddings`` is the ColPali query embedding: an (M, D) array of
        per-token query vectors. Returns a list of dicts shaped like the Milvus
        manager: ``{"pdf_path", "page_number", "score", "rank"}``.
        """
        del max_workers  # unused; kept for API parity

        q = _to_2d(query_embeddings)
        if q.shape[1] != self.dim:
            raise ValueError(
                f"Query dim mismatch: got {q.shape[1]}, expected {self.dim}"
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=q.tolist(),
            limit=top_k,
            with_payload=True,
            # Server-side per-request timeout (seconds). The QdrantClient
            # constructor's timeout= is just the gRPC channel timeout; the
            # search itself is capped by this request-level timeout, which
            # defaults to 60s. At 5k-corpus scale (87k pages × ~1k token
            # vectors = ~87M vectors), MaxSim re-ranking exceeds 60s and
            # we hit "Operation 'Search' timed out after 59.99s". 600s
            # is plenty even at 10k corpus.
            timeout=600,
        )

        out: List[dict] = []
        for rank, p in enumerate(results.points, start=1):
            payload = p.payload or {}
            out.append(
                {
                    "pdf_path": payload.get("pdf_path", ""),
                    "page_number": payload.get("page_number"),
                    "score": float(p.score),
                    "rank": rank,
                }
            )
        return out

    def drop_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
            logger.info(f"Dropped collection '{self.collection_name}'")
        else:
            logger.warning(f"Collection '{self.collection_name}' not found.")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def close(self) -> None:
        if hasattr(self, "client"):
            self.client.close()
            logger.info("Closed Qdrant client connection")
