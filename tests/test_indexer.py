# tests/test_indexer.py

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import scipy.sparse

from mmore.index.indexer import Indexer, IndexerConfig

# Import run_index from the correct package path:
from mmore.run_index import index
from mmore.type import MultimodalSample


@pytest.fixture
def sample_jsonl(tmp_path):
    """Creates a temporary JSONL file with sample documents."""
    path = tmp_path / "sample_docs.jsonl"
    sample_data = [
        {"id": "1", "text": "Document text 1", "modalities": [], "metadata": {}},
        {
            "id": "2",
            "text": "Document text 2",
            "modalities": [],
            "metadata": {"author": "Alice"},
        },
    ]
    with open(path, "w", encoding="utf-8") as f:
        for entry in sample_data:
            f.write(json.dumps(entry) + "\n")
    return path


@patch("mmore.run_index.Indexer.from_documents")
def test_index_invocation(mock_from_documents, sample_jsonl):
    """
    Tests that index function loads the config and calls Indexer.from_documents.
    """
    mock_indexer_config = MagicMock()
    mock_indexer_config.collection_name = "test_collection"
    mock_indexer_config.documents_path = str(sample_jsonl)

    with patch("mmore.run_index.load_config", return_value=mock_indexer_config):
        index(config_file="fake_config.yml")
    mock_from_documents.assert_called_once()

    call_args = mock_from_documents.call_args[1]
    assert call_args["collection_name"] == "test_collection"


def _make_sparse_matrix(n_rows: int = 1, vocab_size: int = 4) -> scipy.sparse.coo_array:
    """Return a tiny sparse matrix suitable for backend insert tests."""
    data = np.array([0.5, 0.3], dtype=np.float32)
    row = np.zeros(2, dtype=np.int32)
    col = np.array([0, 2], dtype=np.int32)
    return scipy.sparse.coo_array(
        (data, (row, col)), shape=(n_rows, vocab_size), dtype=np.float32
    )


@patch("mmore.index.backends.milvus_backend.MilvusClient")
@patch("mmore.index.indexer.DenseModel.from_config")
@patch("mmore.index.indexer.SparseModel.from_config")
def test_indexer_integration(
    mock_sparse_model, mock_dense_model, mock_milvus_client, sample_jsonl
):
    """
    Tests the Indexer class with mocked embeddings and a mocked Milvus backend.
    """
    mock_dense_model.return_value.embed_documents.return_value = [
        np.array([0.01, 0.02]),
        np.array([0.03, 0.04]),
    ]
    mock_dense_model.return_value.embed_query.return_value = [0.0, 0.0]

    # Sparse embed_documents must return one sparse row per document.
    sparse_row = _make_sparse_matrix(1, 4)
    mock_sparse_model.return_value.embed_documents.return_value = [
        sparse_row,
        sparse_row,
    ]

    client_instance = mock_milvus_client.return_value
    client_instance.has_collection.return_value = False
    client_instance.insert.return_value = {"insert_count": 2}
    client_instance.prepare_index_params.return_value = MagicMock()
    client_instance.list_collections.return_value = []

    from mmore.index.backends.milvus_backend import MilvusBackend
    from mmore.rag.model.dense.base import DenseModelConfig
    from mmore.rag.model.sparse.base import SparseModelConfig

    dense_cfg = DenseModelConfig(model_name="debug", is_multimodal=False)
    sparse_cfg = SparseModelConfig(model_name="splade", is_multimodal=False)

    backend = MilvusBackend.__new__(MilvusBackend)
    backend.client = client_instance

    indexer = Indexer(
        dense_model_config=dense_cfg,
        sparse_model_config=sparse_cfg,
        backend=backend,
    )
    docs = MultimodalSample.from_jsonl(str(sample_jsonl))
    indexer.index_documents(docs, collection_name="test_collection")

    assert client_instance.create_collection.called, (
        "Should create collection if it does not exist"
    )
    assert client_instance.insert.called, "Should insert documents into the backend"


@patch("mmore.index.backends.milvus_backend.MilvusClient")
@patch("mmore.index.indexer.DenseModel.from_config")
@patch("mmore.index.indexer.SparseModel.from_config")
def test_index_documents_error(
    mock_sparse_model, mock_dense_model, mock_milvus_client, sample_jsonl
):
    """
    Tests that an exception is raised if insertion fails.
    """
    mock_dense_model.return_value.embed_documents.return_value = [
        np.array([0.01, 0.02])
    ]
    mock_dense_model.return_value.embed_query.return_value = [0.0, 0.0]

    sparse_row = _make_sparse_matrix(1, 4)
    mock_sparse_model.return_value.embed_documents.return_value = [sparse_row]

    client_instance = mock_milvus_client.return_value
    client_instance.has_collection.return_value = False
    client_instance.insert.side_effect = Exception("Insertion error")
    client_instance.prepare_index_params.return_value = MagicMock()

    from mmore.index.backends.milvus_backend import MilvusBackend
    from mmore.rag.model.dense.base import DenseModelConfig
    from mmore.rag.model.sparse.base import SparseModelConfig

    dense_cfg = DenseModelConfig(model_name="debug", is_multimodal=False)
    sparse_cfg = SparseModelConfig(model_name="splade", is_multimodal=False)

    backend = MilvusBackend.__new__(MilvusBackend)
    backend.client = client_instance

    indexer = Indexer(
        dense_model_config=dense_cfg,
        sparse_model_config=sparse_cfg,
        backend=backend,
    )
    docs = MultimodalSample.from_jsonl(str(sample_jsonl))[:1]

    with pytest.raises(Exception, match="Insertion error"):
        indexer.index_documents(docs)
