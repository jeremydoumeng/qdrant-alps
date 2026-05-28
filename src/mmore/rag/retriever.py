"""
Vector database retriever using a pluggable backend for efficient similarity search.
Works in conjunction with the Indexer class for document retrieval.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, cast, get_args

import torch
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_milvus.utils.sparse import BaseSparseEmbedding
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from ..index.backends import get_backend
from ..index.backends.base import Hit, VectorBackend
from ..index.indexer import DBConfig
from ..utils import load_config
from .model.dense.base import DenseModel, DenseModelConfig
from .model.sparse.base import SparseModel, SparseModelConfig

logger = logging.getLogger(__name__)


@dataclass
class RetrieverConfig:
    db: DBConfig = field(default_factory=DBConfig)
    hybrid_search_weight: float = 0.5
    k: int = 1
    collection_name: str = "my_docs"
    use_web: bool = False
    reranker_model_name: Optional[str] = "BAAI/bge-reranker-base"


class Retriever(BaseRetriever):
    """Handles similarity-based document retrieval via the VectorBackend protocol."""

    dense_model: Embeddings
    sparse_model: BaseSparseEmbedding
    backend: VectorBackend
    hybrid_search_weight: float
    k: int
    use_web: bool
    reranker_model: Optional[PreTrainedModel]
    reranker_tokenizer: Optional[PreTrainedTokenizerBase]

    _search_types = Literal["dense", "sparse", "hybrid"]

    # Preserve original weight mapping (keys match the search_type argument).
    # Note: "dense" maps to weight=0 and "sparse" to weight=1 — this is the
    # original behaviour and is intentionally left unchanged.
    _search_weights = {"dense": 0, "sparse": 1}

    @classmethod
    def from_config(cls, config: str | RetrieverConfig) -> "Retriever":
        if isinstance(config, str):
            config = load_config(config, RetrieverConfig)

        backend = get_backend(config.db)

        if not backend.has_collection(config.collection_name):
            raise ValueError(
                f"The vector database has not been initialised yet / does not have "
                f"a collection '{config.collection_name}'. "
                "Ensure the path is valid and was already populated by the indexer."
            )

        models = backend.describe_models(config.collection_name)

        dense_model_config = cast(
            DenseModelConfig,
            DenseModelConfig(
                model_name=models["dense"]["model_name"],
                is_multimodal=models["dense"].get("is_multimodal", False),
            ),
        )
        dense_model = DenseModel.from_config(dense_model_config)
        logger.info(f"Loaded dense model: {dense_model_config}")

        sparse_model_config = cast(
            SparseModelConfig,
            SparseModelConfig(
                model_name=models["sparse"]["model_name"],
                is_multimodal=models["sparse"].get("is_multimodal", False),
            ),
        )
        sparse_model = SparseModel.from_config(sparse_model_config)
        logger.info(f"Loaded sparse model: {sparse_model_config}")

        if config.reranker_model_name:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
            reranker_tokenizer = AutoTokenizer.from_pretrained(
                config.reranker_model_name
            )
            reranker_model = AutoModelForSequenceClassification.from_pretrained(
                config.reranker_model_name
            ).to(device)
            logger.info(f"Loaded reranker model: {config.reranker_model_name}")
        else:
            reranker_model = reranker_tokenizer = None

        return cls(
            dense_model=dense_model,
            sparse_model=sparse_model,
            backend=backend,
            hybrid_search_weight=config.hybrid_search_weight,
            k=config.k,
            use_web=config.use_web,
            reranker_model=reranker_model,
            reranker_tokenizer=reranker_tokenizer,
        )

    def compute_query_embeddings(
        self, query: str
    ) -> Tuple[List[float], Dict[int, float]]:
        """Compute both dense and sparse embeddings for the query."""
        dense_embedding: List[float] = self.dense_model.embed_query(query)
        sparse_embedding: Dict[int, float] = self.sparse_model.embed_query(query)
        return dense_embedding, sparse_embedding

    def retrieve(
        self,
        query: str,
        collection_name: str = "my_docs",
        partition_names: Optional[List[str]] = None,
        min_score: float = -1.0,
        k: int = 1,
        output_fields: List[str] = ["text", "paragraph_positions"],  # noqa: B006
        search_type: str = "hybrid",
        document_ids: List[str] = [],  # noqa: B006
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k similar documents for a given query.

        Returns a list of result dicts in the same format as before:
        ``{"id": ..., "distance": ..., "entity": {"text": ..., ...}}``.

        Parameters
        ----------
        query:
            Search query string.
        collection_name:
            Name of the collection to search in.
        partition_names:
            Restrict search to these logical partitions (optional).
        min_score:
            Minimum similarity score threshold.
        k:
            Number of documents to return.
        output_fields:
            Fields to include (kept for API compatibility; the backend
            always returns text and all stored metadata).
        search_type:
            One of ``"dense"``, ``"sparse"``, or ``"hybrid"``.
        document_ids:
            Candidate document IDs to restrict the search to.
        """
        if k == 0:
            return []

        assert search_type in get_args(self._search_types), (
            f"Invalid search_type: {search_type!r}. "
            "Must be 'dense', 'sparse', or 'hybrid'."
        )

        weight = self._search_weights.get(search_type, self.hybrid_search_weight)

        dense_emb, sparse_emb = self.compute_query_embeddings(query)

        filter_expr: Optional[str] = None
        if document_ids:
            ids_str = ",".join(f'"{d}"' for d in document_ids)
            filter_expr = f"document_id in [{ids_str}]"

        hits: List[Hit] = self.backend.search(
            name=collection_name,
            dense_query=dense_emb,
            sparse_query=sparse_emb,
            k=k,
            weight=weight,
            filter=filter_expr,
            partition_names=partition_names,
        )

        # Convert Hit objects to the dict format callers expect.
        def _to_dict(h: Hit) -> Dict[str, Any]:
            return {
                "id": h.id,
                "distance": h.score,
                "entity": {"text": h.text, **h.metadata},
            }

        return [_to_dict(h) for h in hits if h.score >= min_score]

    def batch_retrieve(
        self,
        queries: List[str],
        collection_name: str = "my_docs",
        partition_names: List[str] = [],
        min_score: float = -1.0,
        k: int = 1,
        output_fields: List[str] = ["text", "paragraph_positions"],
        search_type: str = "hybrid",
    ) -> List[List[Dict[str, Any]]]:
        """Batch retrieve documents for multiple queries."""
        return [
            self.retrieve(
                query=query,
                collection_name=collection_name,
                partition_names=partition_names or None,
                min_score=min_score,
                k=k,
                output_fields=output_fields,
                search_type=search_type,
            )
            for query in queries
        ]

    def rerank(
        self, query: str, docs: List[Document], batch_size: int = 32
    ) -> List[Document]:
        """Re-rank documents using the reranker model in efficient batches."""
        assert self.reranker_tokenizer is not None
        assert self.reranker_model is not None

        if not docs:
            return []

        scores = []
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i : i + batch_size]
            inputs = self.reranker_tokenizer(
                [query] * len(batch_docs),
                [doc.page_content for doc in batch_docs],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.reranker_model.device)
            with torch.no_grad():
                logits = self.reranker_model(**inputs).logits.squeeze(-1)
            scores.extend((doc, score.item()) for doc, score in zip(batch_docs, logits))

        return [doc for doc, _ in sorted(scores, key=lambda x: x[1], reverse=True)]

    def _get_relevant_documents(
        self,
        query: str | Dict[str, Any],
        *,
        run_manager: CallbackManagerForRetrieverRun,
        **kwargs: Any,
    ) -> List[Document]:
        """Retrieve relevant documents. Required for LangChain compatibility."""

        if isinstance(query, str):
            query_input: str = query
            collection_name: str = kwargs.get("collection_name", "my_docs")
            document_ids: List[str] = kwargs.get("document_ids", [])
        else:
            if "input" not in query:
                raise ValueError("Missing query input")
            query_input = query["input"]
            collection_name = query.get("collection_name", "my_docs")
            document_ids = query.get("document_ids", [])

        partition_names: Optional[List[str]] = kwargs.get("partition_names", None)
        min_score: float = kwargs.get("min_score", -1.0)
        k: int = kwargs.get("k", self.k)

        if k == 0:
            return []

        results = self.retrieve(
            query=query_input,
            collection_name=collection_name,
            partition_names=partition_names,
            min_score=min_score,
            k=k,
            document_ids=document_ids,
        )

        def parse_result(result: Dict[str, Any], i: int, offset: int = 0) -> Document:
            return Document(
                page_content=result["entity"]["text"],
                metadata={
                    "id": result["id"],
                    "rank": offset + i + 1,
                    "similarity": result["distance"],
                    "paragraph_positions": result["entity"].get(
                        "paragraph_positions", []
                    ),
                },
            )

        def parse_results(
            results: List[Dict[str, Any]], offset: int = 0
        ) -> List[Document]:
            return [parse_result(result, i, offset) for i, result in enumerate(results)]

        if self.use_web:
            web_docs = self._get_web_documents(query_input, max_results=self.k)
            milvus_docs = parse_results(results, len(web_docs))
            docs = web_docs + milvus_docs
        else:
            docs = parse_results(results)

        if self.reranker_model:
            docs = self.rerank(query_input, docs)

        return docs

    def _get_web_documents(self, query: str, max_results: int = 5) -> List[Document]:
        """Fetch additional context from the web via DuckDuckGo."""
        logger.info("Performing web search...")
        try:
            from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
            wrapper = DuckDuckGoSearchAPIWrapper()
            results = wrapper.results(query, max_results=max_results)
            return [
                Document(
                    page_content=result["snippet"],
                    metadata={
                        "source": "duckduckgo",
                        "url": result["link"],
                        "title": result["title"],
                        "rank": i + 1,
                    },
                )
                for i, result in enumerate(results)
            ]
        except Exception as e:
            logger.warning(f"Langchain-DuckDuckGo search failed: {e}")
            return []

    def get_documents_by_ids(
        self, doc_ids: list[str], collection_name: str = "my_docs"
    ) -> list[Document]:
        """Fetch documents with the specified IDs from the vector store."""
        if not doc_ids:
            return []

        ids_str = ",".join(f'"{d}"' for d in doc_ids)
        expr = f"id in [{ids_str}]"
        logger.info(f"Querying vector store by expr: {expr}")

        results = self.backend.query(collection_name, expr, ["id", "text"])

        if not results:
            logger.warning(f"Warning: No documents found for the given IDs: {doc_ids}")
        else:
            found_ids = {row["id"] for row in results}
            missing_ids = [d for d in doc_ids if d not in found_ids]
            if missing_ids:
                logger.warning(
                    f"Warning: The following IDs were not found: {missing_ids}"
                )

        return [
            Document(page_content=row["text"], metadata={"id": row["id"]})
            for row in results
        ]

    def list_files(
        self, collection_name: str, limit: int = 16000
    ) -> List[Dict[str, Any]]:
        """
        List up to *limit* unique files currently stored in the database.
        """
        try:
            results = self.backend.query(
                name=collection_name,
                filter='document_id != ""',
                output_fields=["document_id", "filename"],
                limit=limit,
            )

            id_to_filename: Dict[str, str] = {}
            for res in results:
                doc_id = res.get("document_id") or res.get("entity", {}).get(
                    "document_id"
                )
                fname = res.get("filename") or res.get("entity", {}).get(
                    "filename", "Unknown"
                )
                if doc_id:
                    id_to_filename[doc_id] = fname

            return [
                {"id": doc_id, "filename": fname}
                for doc_id, fname in id_to_filename.items()
            ]

        except Exception as e:
            logger.error(f"Error listing files: {e}")
            raise e
