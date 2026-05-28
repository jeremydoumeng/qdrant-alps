"""
Qdrant backend — wraps QdrantClient (local/embedded mode) with the VectorBackend protocol.

Install with:  pip install mmore[qdrant]

Design notes
------------
* **Local mode**: ``QdrantClient(path=<dir>)`` — no server required, same
  "point at a local path" UX as milvus-lite, and works on ARM64.
* **ID mapping**: Qdrant point IDs must be unsigned integers or UUIDs.
  String chunk IDs from mmore are converted via ``uuid.uuid5`` so the mapping
  is deterministic and the original string is stored in the payload under the
  key ``_str_id``.
* **Sparse vectors**: the sparse embedding stored by the Indexer is a
  ``Dict[int, float]`` (output of SpladeSparseEmbedding.embed_documents).
  It is converted to Qdrant's ``SparseVector(indices, values)`` directly.
* **Hybrid search**: uses Qdrant's ``query_points`` with two ``Prefetch``
  legs (dense + sparse) fused by RRF.  RRF ignores the *weight* parameter;
  this is documented as an approximation — rankings will differ slightly from
  Milvus's WeightedRanker.
* **Partitions**: emulated via a payload field ``_partition``.  At insert
  time each point's payload is tagged; at search/query time a must-condition
  is added to the Qdrant filter.
* **Model configs**: persisted as a sentinel point whose UUID is derived
  from ``_meta_<collection_name>``.  This point is excluded from all
  user-facing queries.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Dict, List, Optional

from .base import Hit

logger = logging.getLogger(__name__)

# Namespace for deterministic UUID generation from string IDs.
_UUID_NS = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")  # uuid.NAMESPACE_URL

# Payload keys
_STR_ID_KEY = "_str_id"      # stores original string chunk id
_PARTITION_KEY = "_partition"  # stores logical partition name
_META_KEY = "_is_meta"        # marks the model-config sentinel point


def _str_to_uuid(s: str) -> str:
    """Convert an arbitrary string to a deterministic UUID string."""
    return str(uuid.uuid5(_UUID_NS, s))


def _meta_point_uuid(collection_name: str) -> str:
    return _str_to_uuid(f"_meta_{collection_name}")


def _parse_filter(expr: Optional[str], partition_names: Optional[List[str]] = None):
    """
    Convert a Milvus-style filter expression to a Qdrant Filter.

    Supported patterns
    ------------------
    * ``field in ["a", "b", ...]``
    * ``field == 'value'``
    * ``field != 'value'``   (including ``field != ""``)

    Raises ``ValueError`` for unsupported patterns.
    """
    from qdrant_client.models import (
        FieldCondition,
        Filter,
        IsEmptyCondition,
        MatchAny,
        MatchValue,
        PayloadField,
    )

    must: list[Any] = []
    must_not: list[Any] = []

    if expr:
        expr = expr.strip()

        # field in ["a", "b"]
        m = re.fullmatch(r'(\w+)\s+in\s+\[(.+)\]', expr, re.DOTALL)
        if m:
            field_name = m.group(1)
            values = re.findall(r'"([^"]*)"', m.group(2))
            if not values:
                values = re.findall(r"'([^']*)'", m.group(2))
            must.append(FieldCondition(key=field_name, match=MatchAny(any=values)))

        else:
            # field == 'value'
            m = re.fullmatch(r'(\w+)\s*==\s*["\']([^"\']*)["\']', expr)
            if m:
                must.append(
                    FieldCondition(key=m.group(1), match=MatchValue(value=m.group(2)))
                )
            else:
                # field != 'value'
                m = re.fullmatch(r'(\w+)\s*!=\s*["\']([^"\']*)["\']', expr)
                if m:
                    field_name, value = m.group(1), m.group(2)
                    if value == "":
                        # Exclude points where field is missing or is an empty string.
                        must_not.append(
                            IsEmptyCondition(is_empty=PayloadField(key=field_name))
                        )
                        must_not.append(
                            FieldCondition(key=field_name, match=MatchValue(value=""))
                        )
                    else:
                        must_not.append(
                            FieldCondition(
                                key=field_name, match=MatchValue(value=value)
                            )
                        )
                else:
                    raise ValueError(
                        f"Qdrant backend does not support the filter expression "
                        f"{expr!r}. Supported patterns: "
                        "'field in [...]', 'field == X', 'field != X'."
                    )

    # Always exclude the meta point from user-facing results.
    must_not.append(FieldCondition(key=_META_KEY, match=MatchValue(value=True)))

    # Partition emulation.
    if partition_names:
        must.append(
            FieldCondition(
                key=_PARTITION_KEY, match=MatchAny(any=list(partition_names))
            )
        )

    return Filter(must=must or None, must_not=must_not or None)


class QdrantBackend:
    """
    VectorBackend implementation backed by a local Qdrant instance.

    Parameters
    ----------
    uri:
        Path to the directory where Qdrant stores its data.  Equivalent to
        the ``path`` argument of ``QdrantClient``.
    """

    def __init__(self, uri: str) -> None:
        try:
            from qdrant_client import QdrantClient
        except ImportError:
            raise ImportError(
                "qdrant-client is not installed. "
                "Install the Qdrant backend with:  pip install mmore[qdrant]"
            )

        if uri.startswith("http://") or uri.startswith("https://"):
            logger.info("Connecting to Qdrant server at %s", uri)
            # timeout=120: Qdrant's collection-creation PUT can take ~10s
            # server-side (HNSW + sparse SPLADE config); the client's default
            # 5s timeout cause the call to fail even though the server is
            # still busy producing a 200. Subsequent inserts on large
            # multi-vector batches can also take >5s. 120s is generous but
            # never the bottleneck for healthy queries.
            self._client = QdrantClient(url=uri, timeout=120)
        else:
            logger.info("Initialising Qdrant local backend at %s", uri)
            self._client = QdrantClient(path=uri)

    # ------------------------------------------------------------------ #
    # Collection management                                                #
    # ------------------------------------------------------------------ #

    def has_collection(self, name: str) -> bool:
        return self._client.collection_exists(name)

    def create_collection(
        self,
        name: str,
        dense_dim: int,
        dense_model_config: Dict[str, Any],
        sparse_model_config: Dict[str, Any],
    ) -> None:
        from qdrant_client.models import (
            Distance,
            SparseIndexParams,
            SparseVectorParams,
            VectorParams,
        )

        # VectorsConfig is Union[VectorParams, Dict[str, VectorParams]] in
        # qdrant-client >= 1.7 — cannot be instantiated directly.  Pass a
        # plain dict of named vectors instead.
        self._client.create_collection(
            collection_name=name,
            vectors_config={"dense": VectorParams(size=dense_dim, distance=Distance.COSINE)},
            sparse_vectors_config={
                "sparse": SparseVectorParams(index=SparseIndexParams())
            },
        )

        # Persist model configs as a sentinel meta point.
        self._upsert_meta(name, dense_model_config, sparse_model_config)

    def list_collections(self) -> List[str]:
        return [c.name for c in self._client.get_collections().collections]

    # ------------------------------------------------------------------ #
    # Write                                                                #
    # ------------------------------------------------------------------ #

    def insert(
        self,
        name: str,
        partition: Optional[str],
        rows: List[Dict[str, Any]],
    ) -> int:
        from qdrant_client.models import PointStruct, SparseVector

        points: List[PointStruct] = []
        for row in rows:
            str_id: str = str(row["id"])
            point_id = _str_to_uuid(str_id)

            # sparse_embedding is Dict[int, float] from SpladeSparseEmbedding.
            sparse_dict: Dict[int, float] = row["sparse_embedding"]
            sparse_vec = SparseVector(
                indices=list(sparse_dict.keys()),
                values=list(sparse_dict.values()),
            )

            payload: Dict[str, Any] = {
                _STR_ID_KEY: str_id,
                "document_id": str(row.get("document_id", "")),
                "text": str(row.get("text", "")),
                _META_KEY: False,
            }
            if partition is not None:
                payload[_PARTITION_KEY] = partition

            # Forward all extra metadata fields.
            skip = {"id", "document_id", "text", "dense_embedding", "sparse_embedding"}
            for k, v in row.items():
                if k not in skip:
                    payload[k] = v

            points.append(
                PointStruct(
                    id=point_id,
                    vector={
                        "dense": list(row["dense_embedding"]),
                        "sparse": sparse_vec,
                    },
                    payload=payload,
                )
            )

        self._client.upsert(collection_name=name, points=points)
        return len(points)

    def delete(self, name: str, filter: str) -> None:
        from qdrant_client.models import FilterSelector

        qdrant_filter = _parse_filter(filter)
        self._client.delete(
            collection_name=name,
            points_selector=FilterSelector(filter=qdrant_filter),
        )

    def flush(self, name: str) -> None:
        # Qdrant local mode writes are synchronous — nothing to flush.
        pass

    def close(self) -> None:
        """Release the file lock held by the local QdrantClient."""
        self._client.close()

    # ------------------------------------------------------------------ #
    # Read                                                                 #
    # ------------------------------------------------------------------ #

    def search(
        self,
        name: str,
        dense_query: List[float],
        sparse_query: Dict[int, float],
        k: int,
        weight: float = 0.5,
        filter: Optional[str] = None,
        partition_names: Optional[List[str]] = None,
    ) -> List[Hit]:
        """
        Hybrid search using Qdrant ``query_points`` with RRF fusion.

        Note: the *weight* parameter is not used for fusion (RRF is
        weight-agnostic).  Results will differ slightly from Milvus's
        WeightedRanker — this is expected and documented.
        """
        from qdrant_client.models import Fusion, FusionQuery, Prefetch, SparseVector

        qdrant_filter = _parse_filter(filter, partition_names)

        prefetch = [
            Prefetch(
                query=dense_query,
                using="dense",
                limit=k * 2,
                filter=qdrant_filter,
            ),
            Prefetch(
                query=SparseVector(
                    indices=list(sparse_query.keys()),
                    values=list(sparse_query.values()),
                ),
                using="sparse",
                limit=k * 2,
                filter=qdrant_filter,
            ),
        ]

        results = self._client.query_points(
            collection_name=name,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=k,
            with_payload=True,
        )

        hits: List[Hit] = []
        for r in results.points:
            payload = dict(r.payload or {})
            str_id = payload.pop(_STR_ID_KEY, str(r.id))
            payload.pop(_META_KEY, None)
            text = str(payload.pop("text", ""))
            hits.append(
                Hit(
                    id=str_id,
                    score=float(r.score),
                    text=text,
                    metadata=payload,
                )
            )
        return hits

    def query(
        self,
        name: str,
        filter: str,
        output_fields: List[str],
        limit: int = 16000,
    ) -> List[Dict[str, Any]]:
        qdrant_filter = _parse_filter(filter)

        results, _ = self._client.scroll(
            collection_name=name,
            scroll_filter=qdrant_filter,
            limit=limit,
            with_payload=True,
        )

        output: List[Dict[str, Any]] = []
        for point in results:
            payload = dict(point.payload or {})
            str_id = payload.pop(_STR_ID_KEY, str(point.id))
            payload.pop(_META_KEY, None)
            payload["id"] = str_id

            row: Dict[str, Any] = {}
            for field_name in output_fields:
                if field_name == "id":
                    row["id"] = str_id
                else:
                    row[field_name] = payload.get(field_name)
            output.append(row)

        return output

    # ------------------------------------------------------------------ #
    # Metadata                                                             #
    # ------------------------------------------------------------------ #

    def describe_models(self, name: str) -> Dict[str, Any]:
        meta_id = _meta_point_uuid(name)
        results = self._client.retrieve(
            collection_name=name,
            ids=[meta_id],
            with_payload=True,
        )
        if not results:
            raise RuntimeError(
                f"No model metadata found in Qdrant collection '{name}'. "
                "The collection may have been created outside of mmore."
            )
        payload = results[0].payload or {}
        return {
            "dense": payload.get("dense_model_config", {}),
            "sparse": payload.get("sparse_model_config", {}),
        }

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _upsert_meta(
        self,
        name: str,
        dense_model_config: Dict[str, Any],
        sparse_model_config: Dict[str, Any],
    ) -> None:
        """Store model configs as a sentinel point in the collection."""
        from qdrant_client.models import PointStruct

        meta_id = _meta_point_uuid(name)
        collection_info = self._client.get_collection(name)
        dense_dim = collection_info.config.params.vectors["dense"].size

        payload = {
            _META_KEY: True,
            "document_id": "",
            "dense_model_config": dense_model_config,
            "sparse_model_config": sparse_model_config,
        }
        self._client.upsert(
            collection_name=name,
            points=[
                PointStruct(
                    id=meta_id,
                    vector={"dense": [0.0] * dense_dim},
                    payload=payload,
                )
            ],
        )
