"""
Milvus backend — wraps MilvusClient with the VectorBackend protocol.

This is a pure refactor of the logic that previously lived in
``src/mmore/index/indexer.py``.  Index params, field names, metric types and
everything else are kept byte-for-byte identical to the original.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from pymilvus import AnnSearchRequest, CollectionSchema, DataType, FieldSchema, MilvusClient, WeightedRanker

from .base import Hit

logger = logging.getLogger(__name__)

# Payload key used to store the logical partition name inside Milvus dynamic fields.
_PARTITION_FIELD = "_partition"


class MilvusBackend:
    """VectorBackend implementation backed by a local MilvusClient (milvus-lite)."""

    def __init__(self, uri: str, db_name: str) -> None:
        self.client = MilvusClient(uri, db_name=db_name, enable_sparse=True)

    # ------------------------------------------------------------------ #
    # Collection management                                                #
    # ------------------------------------------------------------------ #

    def has_collection(self, name: str) -> bool:
        return bool(self.client.has_collection(name))

    def create_collection(
        self,
        name: str,
        dense_dim: int,
        dense_model_config: dict[str, Any],
        sparse_model_config: dict[str, Any],
    ) -> None:
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=128),
            FieldSchema(name="document_id", dtype=DataType.VARCHAR, max_length=128),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="dense_embedding", dtype=DataType.FLOAT_VECTOR, dim=dense_dim),
            FieldSchema(name="sparse_embedding", dtype=DataType.SPARSE_FLOAT_VECTOR),
        ]
        schema = CollectionSchema(fields, enable_dynamic_field=True)

        index_params = self._build_index_params(dense_model_config, sparse_model_config)

        self.client.create_collection(
            collection_name=name,
            schema=schema,
            index_params=index_params,
        )

    def _build_index_params(
        self,
        dense_model_config: dict[str, Any],
        sparse_model_config: dict[str, Any],
    ):
        index_params = self.client.prepare_index_params()

        index_params.add_index(
            field_name="dense_embedding",
            model_name=dense_model_config["model_name"],
            is_multimodal=dense_model_config["is_multimodal"],
            metric_type="COSINE",
            index_type="IVF_FLAT",
            params={"nlist": 128},
        )

        index_params.add_index(
            field_name="sparse_embedding",
            model_name=sparse_model_config["model_name"],
            is_multimodal=sparse_model_config["is_multimodal"],
            metric_type="IP",
            index_type="SPARSE_INVERTED_INDEX",
        )

        return index_params

    def list_collections(self) -> list[str]:
        return list(self.client.list_collections())

    # ------------------------------------------------------------------ #
    # Write                                                                #
    # ------------------------------------------------------------------ #

    def insert(
        self,
        name: str,
        partition: Optional[str],
        rows: list[dict[str, Any]],
    ) -> int:
        # Tag each row with the partition name so it can be queried later.
        if partition is not None:
            for row in rows:
                row[_PARTITION_FIELD] = partition

        result = self.client.insert(
            data=rows,
            collection_name=name,
            partition_name=partition,
        )
        return int(result["insert_count"])

    def delete(self, name: str, filter: str) -> None:
        self.client.delete(collection_name=name, filter=filter)

    def flush(self, name: str) -> None:
        self.client.flush(name)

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
        search_param_dense = {
            "data": [dense_query],
            "anns_field": "dense_embedding",
            "param": {"metric_type": "COSINE", "params": {"nprobe": 10}},
            "limit": k,
            "expr": filter,
        }
        search_param_sparse = {
            "data": [sparse_query],
            "anns_field": "sparse_embedding",
            "param": {"metric_type": "IP", "params": {"nprobe": 10}},
            "limit": k,
            "expr": filter,
        }

        req_dense = AnnSearchRequest(**search_param_dense)
        req_sparse = AnnSearchRequest(**search_param_sparse)

        raw = self.client.hybrid_search(
            reqs=[req_dense, req_sparse],
            ranker=WeightedRanker(weight, 1 - weight),
            limit=k,
            output_fields=["text"],
            collection_name=name,
            partition_names=partition_names,
        )

        hits: list[Hit] = []
        for r in raw[0]:  # raw[0]: results for the single query
            entity = r.get("entity", {})
            hits.append(
                Hit(
                    id=str(r["id"]),
                    score=float(r["distance"]),
                    text=str(entity.get("text", "")),
                    metadata={k: v for k, v in entity.items() if k != "text"},
                )
            )
        return hits

    def query(
        self,
        name: str,
        filter: str,
        output_fields: list[str],
        limit: int = 16000,
    ) -> list[dict[str, Any]]:
        return list(
            self.client.query(
                collection_name=name,
                filter=filter,
                output_fields=output_fields,
                limit=limit,
            )
        )

    # ------------------------------------------------------------------ #
    # Metadata                                                             #
    # ------------------------------------------------------------------ #

    def describe_models(self, name: str) -> dict[str, Any]:
        dense_cfg = self.client.describe_index(name, "dense_embedding")
        sparse_cfg = self.client.describe_index(name, "sparse_embedding")
        return {
            "dense": {
                "model_name": dense_cfg["model_name"],
                "is_multimodal": dense_cfg.get("is_multimodal", "False") == "True",
            },
            "sparse": {
                "model_name": sparse_cfg["model_name"],
                "is_multimodal": sparse_cfg.get("is_multimodal", "False") == "True",
            },
        }
