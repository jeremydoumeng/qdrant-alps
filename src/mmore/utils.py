import logging
import os
from typing import TYPE_CHECKING, Dict, List, Type, TypeVar, Union, cast

import yaml
from dacite import from_dict

if TYPE_CHECKING:
    from .index.indexer import Indexer
    from .rag.retriever import Retriever, RetrieverConfig
    from .type import MultimodalSample

T = TypeVar("T")


def expand_env_vars(obj):
    if isinstance(obj, dict):
        return {key: expand_env_vars(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [expand_env_vars(item) for item in obj]
    elif isinstance(obj, str):
        return os.path.expandvars(obj)
    else:
        return obj


def load_config(yaml_dict_or_path: Union[str, Dict, T], config_class: Type[T]) -> T:
    if isinstance(yaml_dict_or_path, config_class):
        return yaml_dict_or_path

    if isinstance(yaml_dict_or_path, str):
        with open(yaml_dict_or_path, "r") as file:
            data = yaml.safe_load(file)
    else:
        data = yaml_dict_or_path

    # support $ROOT_IN_DIR, $ROOT_OUT_DIR
    data = expand_env_vars(data)

    return from_dict(config_class, cast(Dict, data))


# Custom Dumper to preserve \n and avoid wrapping
class LiteralStringDumper(yaml.SafeDumper):
    pass


def str_presenter(dumper, data):
    if "\n" in data or "\r" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style='"')
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


LiteralStringDumper.add_representer(str, str_presenter)


# Cache indexers in memory
indexers = {}
retrievers = {}


def create_new_indexer(
    collection_name: str,
    uri: str,
    db_name: str,
    backend: str = "milvus",
) -> "Indexer":
    """Create a new indexer with default configuration."""

    from .index.indexer import DBConfig, Indexer, IndexerConfig
    from .rag.model.dense.base import DenseModelConfig
    from .rag.model.sparse.base import SparseModelConfig

    try:
        dense_config = DenseModelConfig(
            model_name="sentence-transformers/all-MiniLM-L6-v2", is_multimodal=False
        )
        sparse_config = SparseModelConfig(model_name="splade", is_multimodal=False)
        db_config = DBConfig(backend=backend, uri=uri, name=db_name)

        config = IndexerConfig(
            dense_model=dense_config, sparse_model=sparse_config, db=db_config
        )

        indexer = Indexer.from_documents(
            config=config, documents=[], collection_name=collection_name
        )
        indexers[collection_name] = indexer
        logging.info(
            "Successfully created new indexer for collection: %s", collection_name
        )
        return indexer
    except Exception as e:
        raise Exception(f"Unable to create a new indexer: {e}") from e


def get_indexer(
    collection_name: str,
    uri: str,
    db_name: str,
    backend: str = "milvus",
) -> "Indexer":
    """Get an existing indexer from cache or load from the collection."""

    from .index.backends import get_backend
    from .index.indexer import DBConfig, Indexer

    if collection_name in indexers:
        return indexers[collection_name]

    try:
        db_config = DBConfig(backend=backend, uri=uri, name=db_name)
        vbackend = get_backend(db_config)

        collections = vbackend.list_collections()

        if collection_name not in collections:
            return create_new_indexer(collection_name, uri, db_name, backend=backend)

        models = vbackend.describe_models(collection_name)

        from .rag.model.dense.base import DenseModelConfig
        from .rag.model.sparse.base import SparseModelConfig

        dense_config = DenseModelConfig(
            model_name=models["dense"]["model_name"],
            is_multimodal=models["dense"].get("is_multimodal", False),
        )
        sparse_config = SparseModelConfig(
            model_name=models["sparse"]["model_name"],
            is_multimodal=models["sparse"].get("is_multimodal", False),
        )

        indexer = Indexer(
            dense_model_config=dense_config,
            sparse_model_config=sparse_config,
            backend=vbackend,
        )
        indexers[collection_name] = indexer
        return indexer
    except Exception as e:
        raise Exception(
            f"Collection '{collection_name}' not found or could not be loaded: {e}"
        ) from e


def get_retriever_from_config(config: "RetrieverConfig") -> "Retriever":
    """Make a retriever from a configuration object."""
    from .rag.retriever import Retriever

    return Retriever.from_config(config)


def get_retriever(uri: str, db_name: str) -> "Retriever":
    """Get an existing retriever from cache or load from the DB uri."""
    from .rag.retriever import RetrieverConfig

    if uri not in retrievers:
        config = load_config({"db": {"uri": uri, "name": db_name}}, RetrieverConfig)
        retrievers[uri] = get_retriever_from_config(config)

    return retrievers[uri]


def process_files_default(
    temp_dir: str,
    collection_name: str,
    extensions: List[str] = [
        ".pdf",
        ".docx",
        ".pptx",
        ".md",
        ".txt",
        ".xlsx",
        ".xls",
        ".csv",
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".mp3",
        ".wav",
        ".aac",
        ".eml",
        ".htm",
        ".html",
    ],
) -> List["MultimodalSample"]:
    from .process.crawler import Crawler, CrawlerConfig
    from .process.dispatcher import Dispatcher, DispatcherConfig
    from .process.post_processor.pipeline import PPPipeline, PPPipelineConfig

    output_path = f"./tmp/{collection_name}"

    crawler_config = CrawlerConfig(
        root_dirs=[temp_dir],
        supported_extensions=extensions,
        output_path=output_path,
    )
    crawler = Crawler(config=crawler_config)
    crawl_result = crawler.crawl()

    dispatcher_config = DispatcherConfig(
        output_path=output_path, use_fast_processors=False, extract_images=True
    )
    dispatcher = Dispatcher(result=crawl_result, config=dispatcher_config)
    raw_documents = sum(list(dispatcher()), [])

    default_config = {
        "pp_modules": [{"type": "chunker"}],
        "output": {"output_path": output_path},
    }
    config: PPPipelineConfig = load_config(default_config, PPPipelineConfig)
    pipeline = PPPipeline.from_config(config)
    return pipeline(raw_documents)
