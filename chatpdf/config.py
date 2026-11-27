import os
from dataclasses import asdict, dataclass, field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass


def _env(name, default, cast=str):
    val = os.getenv(name)
    if val is None or val == "":
        return default
    if cast is bool:
        return val.strip().lower() in ("1", "true", "yes", "on")
    return cast(val)


@dataclass
class Settings:
    # llm: "openai" or "ollama"
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    temperature: float = field(default_factory=lambda: _env("TEMPERATURE", 0.1, float))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))

    # embeddings: "sbert:<model>", "openai:<model>", "ollama:<model>" or "none" (BM25 only)
    embedder: str = field(default_factory=lambda: _env("EMBEDDER", "sbert:BAAI/bge-small-en-v1.5"))
    reranker: str = field(default_factory=lambda: _env("RERANKER", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
    use_reranker: bool = field(default_factory=lambda: _env("USE_RERANKER", True, bool))

    # retrieval
    retrieval_mode: str = "hybrid"  # bm25 | dense | hybrid
    fusion: str = "convex"  # convex | rrf  (RRF fell apart with a weak dense model, see results/)
    alpha: float = 0.5  # weight on dense when fusion == convex
    top_k: int = 6
    candidates: int = 30  # pool handed to the reranker

    # chunking (whitespace tokens, not model tokens - close enough and no tokenizer dependency)
    chunk_size: int = field(default_factory=lambda: _env("CHUNK_SIZE", 128, int))
    chunk_overlap: int = field(default_factory=lambda: _env("CHUNK_OVERLAP", 25, int))

    # answering
    abstain_threshold: float = 0.0  # on the reranker score; 0 disables
    # warn when the best passage covers less than this share of the question's terms
    # (0.43 kept 95% of answerable SQuAD-PDF questions above it with 128-word chunks)
    coverage_warn: float = 0.4
    history_turns: int = 4

    cache_dir: str = field(default_factory=lambda: _env("CACHE_DIR", ".cache"))

    def to_dict(self):
        return asdict(self)
