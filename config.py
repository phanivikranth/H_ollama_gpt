"""Configuration management for the RAG application."""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    """Application configuration with environment variable support."""
    
    # ChromaDB Configuration
    chromadb_path: str = os.getenv("CHROMADB_PATH", "./demo-rag-chroma")
    collection_name: str = os.getenv("COLLECTION_NAME", "rag_app")
    
    # Ollama Configuration
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434/api/embeddings")
    ollama_embedding_model: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest")
    ollama_llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")
    
    # Chunking Configuration
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Retrieval Configuration
    default_n_results: int = int(os.getenv("DEFAULT_N_RESULTS", "10"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "3"))
    
    # Cross-Encoder Configuration
    cross_encoder_model: str = os.getenv(
        "CROSS_ENCODER_MODEL", 
        "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )
    
    # Context Configuration
    max_context_length: int = int(os.getenv("MAX_CONTEXT_LENGTH", "4000"))
    
    # Application Configuration
    app_title: str = os.getenv("APP_TITLE", "Hem GPT1")
    enable_hybrid_search: bool = os.getenv("ENABLE_HYBRID_SEARCH", "true").lower() == "true"
    enable_query_expansion: bool = os.getenv("ENABLE_QUERY_EXPANSION", "true").lower() == "true"
    enable_multi_query: bool = os.getenv("ENABLE_MULTI_QUERY", "true").lower() == "true"
    enable_semantic_chunking: bool = os.getenv("ENABLE_SEMANTIC_CHUNKING", "true").lower() == "true"
    enable_context_compression: bool = os.getenv("ENABLE_CONTEXT_COMPRESSION", "false").lower() == "true"
    
    # Advanced RAG Configuration
    hybrid_search_alpha: float = float(os.getenv("HYBRID_SEARCH_ALPHA", "0.5"))  # Weight for semantic
    query_expansion_variations: int = int(os.getenv("QUERY_EXPANSION_VARIATIONS", "2"))
    context_compression_ratio: float = float(os.getenv("CONTEXT_COMPRESSION_RATIO", "0.5"))
    prompt_template: str = os.getenv("PROMPT_TEMPLATE", "default")  # default, detailed, concise
    
    @classmethod
    def from_env(cls) -> "Config":
        """Create config from environment variables."""
        return cls()


# Global config instance
config = Config.from_env()

