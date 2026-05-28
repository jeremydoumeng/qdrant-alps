from dataclasses import dataclass

from langchain_core.embeddings import Embeddings

from .multimodal import MultimodalEmbeddings

_OPENAI_MODELS = [
    "text-embedding-3-small",
    "text-embedding-3-large",
    "text-embedding-ada-002",
]

_GOOGLE_MODELS = ["textembedding-gecko@001"]

_COHERE_MODELS = [
    "embed-english-light-v2.0",
    "embed-english-v2.0",
    "embed-multilingual-v2.0",
]

_MISTRAL_MODELS = ["mistral-textembedding-7B-v1", "mistral-textembedding-13B-v1"]

_AWS_MODELS = ["amazon-titan-embedding-xlarge", "amazon-titan-embedding-light"]


def _load_openai(model, **kwargs):
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=model, **kwargs)


def _load_cohere(model, **kwargs):
    from langchain_cohere import CohereEmbeddings
    return CohereEmbeddings(model=model, **kwargs)


def _load_mistral(model, **kwargs):
    from langchain_mistralai import MistralAIEmbeddings
    return MistralAIEmbeddings(model=model, **kwargs)


def _load_aws(model, **kwargs):
    from langchain_aws import BedrockEmbeddings
    return BedrockEmbeddings(model_id=model, **kwargs)


def _load_hf(model, **kwargs):
    from langchain_huggingface.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model, model_kwargs={"trust_remote_code": True}, **kwargs)


def _load_fake(**kwargs):
    # Try the langchain_community implementation first; fall back to the
    # built-in stub so the qdrant extra (which omits langchain-community)
    # can still use model_name="debug" for testing.
    try:
        from langchain_community.embeddings import FakeEmbeddings
        return FakeEmbeddings(size=2048)
    except ImportError:
        import random
        from langchain_core.embeddings import Embeddings

        class _InlineFakeEmbeddings(Embeddings):
            """Minimal drop-in for FakeEmbeddings when langchain-community is absent."""

            def embed_documents(self, texts):
                rng = random.Random(42)
                return [[rng.gauss(0, 1) for _ in range(2048)] for _ in texts]

            def embed_query(self, text):
                return self.embed_documents([text])[0]

        return _InlineFakeEmbeddings()


loaders = {
    "OPENAI": _load_openai,
    # 'GOOGLE': VertexAIEmbeddings,
    "COHERE": _load_cohere,
    "MISTRAL": _load_mistral,
    "AWS": _load_aws,
    "HF": _load_hf,
    "FAKE": _load_fake,  # For testing purposes, don't use in production
}


@dataclass
class DenseModelConfig:
    model_name: str
    is_multimodal: bool = False

    @property
    def organization(self) -> str:
        if self.model_name in _OPENAI_MODELS:
            return "OPENAI"
        elif self.model_name in _GOOGLE_MODELS:
            return "GOOGLE"
        elif self.model_name in _COHERE_MODELS:
            return "COHERE"
        elif self.model_name in _MISTRAL_MODELS:
            return "MISTRAL"
        elif self.model_name in _AWS_MODELS:
            return "AWS"
        elif self.model_name == "debug":
            return "FAKE"  # For testing purposes
        else:
            return "HF"


class DenseModel(Embeddings):
    @classmethod
    def from_config(cls, config: DenseModelConfig) -> Embeddings:
        if config.organization == "HF" and config.is_multimodal:
            return MultimodalEmbeddings(model_name=config.model_name)
        else:
            return loaders[config.organization](model=config.model_name)
