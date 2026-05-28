"""
Simple vector database indexer using a pluggable backend.
Supports multimodal documents with chunking capabilities.

Backends
--------
* ``milvus`` (default) — uses milvus-lite (x86_64 only).
* ``qdrant``           — uses Qdrant local mode (ARM64-safe).
  Install with ``pip install mmore[qdrant]``.

Set the backend via the ``db.backend`` key in the IndexerConfig YAML.
"""

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import List, Literal, Optional, cast

from langchain_core.embeddings import Embeddings
from langchain_milvus.utils.sparse import BaseSparseEmbedding
from tqdm import tqdm

from ..rag.model import DenseModel, DenseModelConfig, SparseModel, SparseModelConfig
from ..rag.model.dense.multimodal import MultimodalEmbeddings
from ..type import MultimodalSample
from ..utils import load_config
from .backends import get_backend
from .backends.base import VectorBackend

logger = logging.getLogger(__name__)


@dataclass
class DBConfig:
    """Configuration for the vector database connection."""

    backend: Literal["milvus", "qdrant"] = "milvus"
    uri: str = "./proc_demo.db"
    name: str = "my_db"

    def __post_init__(self):
        valid = ("milvus", "qdrant")
        if self.backend not in valid:
            raise ValueError(
                f"Invalid db.backend {self.backend!r}. Valid values: {valid}. "
                "Make sure you have the required extra installed "
                "(pip install mmore[qdrant] for the Qdrant backend)."
            )


@dataclass
class IndexerConfig:
    """
    Configuration for the Indexer class.

    The ``db.backend`` field selects the vector storage backend:

    * ``milvus`` (default) — existing behaviour, zero migration required.
    * ``qdrant`` — ARM64-safe in-process backend; requires
      ``pip install mmore[qdrant]``.
    """

    dense_model: DenseModelConfig
    sparse_model: SparseModelConfig
    db: DBConfig = field(default_factory=DBConfig)

    def __post_init__(self):
        if isinstance(self.db, dict):
            self.db = DBConfig(**self.db)


class Indexer:
    """Handles document chunking, embedding computation, and vector storage."""

    dense_model: Embeddings
    sparse_model: BaseSparseEmbedding
    backend: VectorBackend

    _DEFAULT_FIELDS = ["id", "text", "dense_embedding", "sparse_embedding"]

    def __init__(
        self,
        dense_model_config: DenseModelConfig,
        sparse_model_config: SparseModelConfig,
        backend: VectorBackend,
    ):
        self.dense_model_config = dense_model_config
        self.dense_model = DenseModel.from_config(dense_model_config)
        self.sparse_model_config = sparse_model_config
        self.sparse_model = SparseModel.from_config(sparse_model_config)
        self.backend = backend

    @classmethod
    def from_config(cls, config: str | IndexerConfig) -> "Indexer":
        if isinstance(config, str):
            config_obj = load_config(config, IndexerConfig)
        else:
            config_obj = config

        backend = get_backend(config_obj.db)
        return cls(
            dense_model_config=config_obj.dense_model,
            sparse_model_config=config_obj.sparse_model,
            backend=backend,
        )

    @classmethod
    def from_documents(
        cls,
        config: str | IndexerConfig,
        documents: List[MultimodalSample],
        collection_name: str = "my_docs",
        partition_name: Optional[str] = None,
        batch_size: int = 64,
    ) -> "Indexer":
        indexer = Indexer.from_config(config)
        indexer.index_documents(
            documents,
            collection_name=collection_name,
            partition_name=partition_name,
            batch_size=batch_size,
        )
        return indexer

    @staticmethod
    def _get_texts(documents: List[MultimodalSample], is_multimodal: bool) -> List[str]:
        if is_multimodal:
            return [MultimodalEmbeddings._multimodal_to_text(doc) for doc in documents]
        else:
            return [doc.text.replace("<attachment>", "") for doc in documents]

    def _dense_dim(self) -> int:
        return len(self.dense_model.embed_query("test"))

    def _index_documents(
        self,
        documents: List[MultimodalSample],
        collection_name: str = "my_docs",
        partition_name: Optional[str] = None,
        batch_size: int = 64,
    ) -> int:
        inserted = 0
        for i in tqdm(
            range(0, len(documents), batch_size), desc="Indexing documents..."
        ):
            batch = documents[i : i + batch_size]

            dense_embeddings = self.dense_model.embed_documents(
                Indexer._get_texts(batch, self.dense_model_config.is_multimodal)
            )
            sparse_embeddings = self.sparse_model.embed_documents(
                Indexer._get_texts(batch, self.sparse_model_config.is_multimodal)
            )

            rows = [
                {
                    "id": sample.id,
                    "document_id": sample.document_id,
                    "text": sample.text,
                    "dense_embedding": d,
                    "sparse_embedding": s,
                    **sample.metadata,
                }
                for sample, d, s in zip(batch, dense_embeddings, sparse_embeddings)
            ]

            inserted += self.backend.insert(
                name=collection_name,
                partition=partition_name,
                rows=rows,
            )

        return inserted

    def index_documents(
        self,
        documents: List[MultimodalSample],
        collection_name: str = "my_docs",
        partition_name: Optional[str] = None,
        batch_size: int = 64,
    ) -> int:
        if not self.backend.has_collection(collection_name):
            logger.info("Creating collection %s", collection_name)
            self.backend.create_collection(
                name=collection_name,
                dense_dim=self._dense_dim(),
                dense_model_config=dataclasses.asdict(self.dense_model_config),
                sparse_model_config=dataclasses.asdict(self.sparse_model_config),
            )
        else:
            logger.info("%s already exists, adding documents to it", collection_name)

        inserted = self._index_documents(
            documents,
            collection_name=collection_name,
            partition_name=partition_name,
            batch_size=batch_size,
        )
        return inserted

    # Convenience wrappers so run_index_api.py does not need to reach
    # through indexer.backend directly.

    def close(self) -> None:
        """Release any resources held by the backend (e.g. Qdrant file lock)."""
        if hasattr(self.backend, "close"):
            self.backend.close()

    def flush(self, collection_name: str) -> None:
        """Persist any buffered writes (delegates to the active backend)."""
        self.backend.flush(collection_name)

    def delete(self, collection_name: str, filter: str) -> None:
        """Delete points matching *filter* (delegates to the active backend)."""
        self.backend.delete(collection_name, filter)

    def query(
        self,
        collection_name: str,
        filter: str,
        output_fields: List[str],
        limit: int = 16000,
    ) -> List[dict]:
        """Non-vector lookup (delegates to the active backend)."""
        return self.backend.query(collection_name, filter, output_fields, limit)


def get_model_from_index(
    collection_name: str,
    backend: VectorBackend,
    index_name: Literal["dense_embedding", "sparse_embedding"] = "dense_embedding",
) -> DenseModelConfig | SparseModelConfig:
    """
    Reconstruct a model config from index metadata stored at creation time.

    .. deprecated::
        Prefer ``backend.describe_models(collection_name)`` directly.
        This helper exists for backward compatibility.
    """
    models = backend.describe_models(collection_name)
    if index_name == "dense_embedding":
        cfg = models["dense"]
        return DenseModelConfig(
            model_name=cfg["model_name"],
            is_multimodal=cfg.get("is_multimodal", False),
        )
    elif index_name == "sparse_embedding":
        cfg = models["sparse"]
        return SparseModelConfig(
            model_name=cfg["model_name"],
            is_multimodal=cfg.get("is_multimodal", False),
        )
    else:
        raise ValueError(
            f"Invalid index_name: {index_name!r}. "
            "Must be 'dense_embedding' or 'sparse_embedding'."
        )
