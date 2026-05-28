import argparse
import logging
from dataclasses import dataclass
from typing import Union

import pandas as pd

from mmore.profiler import enable_profiling_from_env, profile_function

from ..utils import load_config
from .milvuscolpali import MilvusColpaliManager

INDEX_EMOJI = "🗂️"
logger = logging.getLogger(__name__)
logging.basicConfig(
    format=f"[INDEX {INDEX_EMOJI}  -- %(asctime)s] %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S",
)


@dataclass
class MilvusConfig:
    """Vector-store config for the ColPali pipeline.

    The struct is named ``MilvusConfig`` for backward compatibility with
    existing YAML files. Set ``backend: qdrant`` to use the Qdrant native
    multi-vector backend instead (recommended on aarch64 / Alps where
    milvus-lite has no wheel). When ``backend == "qdrant"``, ``db_path``
    may be a filesystem path (Qdrant local mode) or an ``http(s)://`` URL
    (Qdrant server mode).
    """

    db_path: str = "./milvus_data"
    collection_name: str = "pdf_pages"
    dim: int = 128
    create_collection: bool = False
    metric_type: str = "IP"
    backend: str = "milvus"


@dataclass
class IndexConfig:
    milvus: MilvusConfig
    parquet_path: str


def _build_manager(cfg: MilvusConfig):
    """Construct the storage manager matching ``cfg.backend``."""
    backend = cfg.backend.lower()
    if backend == "milvus":
        return MilvusColpaliManager(
            db_path=cfg.db_path,
            collection_name=cfg.collection_name,
            dim=cfg.dim,
            metric_type=cfg.metric_type,
            create_collection=cfg.create_collection,
        )
    if backend == "qdrant":
        from .qdrantcolpali import QdrantColpaliManager

        return QdrantColpaliManager(
            db_path=cfg.db_path,
            collection_name=cfg.collection_name,
            dim=cfg.dim,
            metric_type=cfg.metric_type,
            create_collection=cfg.create_collection,
        )
    raise ValueError(
        f"Unknown ColPali backend {cfg.backend!r}. "
        "Valid values: 'milvus' (default), 'qdrant'."
    )


@profile_function()
def index(config_file: Union[IndexConfig, str]):
    """Load embeddings from parquet and insert them into the vector store."""
    config = load_config(config_file, IndexConfig)

    parquet_path = config.parquet_path
    df = pd.read_parquet(parquet_path)
    logger.info(f"Loaded {len(df)} rows from {parquet_path}")

    manager = _build_manager(config.milvus)
    manager.insert_from_dataframe(df)
    manager.create_index()


if __name__ == "__main__":
    enable_profiling_from_env()
    parser = argparse.ArgumentParser(
        description="Index ColPali PDF embeddings into a local Milvus database."
    )
    parser.add_argument(
        "--config-file", required=True, help="Path to the YAML config file."
    )
    args = parser.parse_args()

    index(args.config_file)
