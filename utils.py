"""Utility functions for the RAG application."""
import logging
import re
from typing import Optional

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("tiktoken not available, using character-based token estimation")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Count tokens in text using tiktoken.
    
    Args:
        text: Text to count tokens for
        model: Model name for tokenizer (default: gpt-3.5-turbo)
    
    Returns:
        Number of tokens
    """
    if TIKTOKEN_AVAILABLE:
        try:
            encoding = tiktoken.encoding_for_model(model)
            return len(encoding.encode(text))
        except Exception as e:
            logger.warning(f"Token counting failed: {e}, using character approximation")
            # Fallback: approximate 1 token = 4 characters
            return len(text) // 4
    else:
        # Fallback: approximate 1 token = 4 characters
        return len(text) // 4


def truncate_context(context: str, max_tokens: int, model: str = "gpt-3.5-turbo") -> str:
    """Truncate context to fit within token limit.
    
    Args:
        context: Context text to truncate
        max_tokens: Maximum number of tokens allowed
        model: Model name for tokenizer
    
    Returns:
        Truncated context string
    """
    tokens = count_tokens(context, model)
    if tokens <= max_tokens:
        return context
    
    if TIKTOKEN_AVAILABLE:
        try:
            # Truncate by removing from the end
            encoding = tiktoken.encoding_for_model(model)
            encoded = encoding.encode(context)
            truncated = encoded[:max_tokens]
            return encoding.decode(truncated)
        except Exception as e:
            logger.warning(f"Token truncation failed: {e}, using character-based truncation")
    
    # Fallback: character-based truncation (approximate 4 chars per token)
    max_chars = max_tokens * 4
    return context[:max_chars]


def sanitize_input(text: str, max_length: int = 10000) -> str:
    """Sanitize user input to prevent injection attacks.
    
    Args:
        text: Input text to sanitize
        max_length: Maximum allowed length
    
    Returns:
        Sanitized text
    """
    if not text or not isinstance(text, str):
        raise ValueError("Input must be a non-empty string")
    
    if len(text) > max_length:
        raise ValueError(f"Input exceeds maximum length of {max_length} characters")
    
    # Remove potentially dangerous patterns
    text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r'javascript:', '', text, flags=re.IGNORECASE)
    
    # Trim whitespace
    text = text.strip()
    
    if not text:
        raise ValueError("Input cannot be empty after sanitization")
    
    return text


def validate_file_upload(file, max_size_mb: int = 50) -> None:
    """Validate uploaded file.
    
    Args:
        file: Uploaded file object
        max_size_mb: Maximum file size in MB
    
    Raises:
        ValueError: If file is invalid
    """
    if file is None:
        raise ValueError("No file provided")
    
    max_size_bytes = max_size_mb * 1024 * 1024
    if file.size > max_size_bytes:
        raise ValueError(f"File size exceeds maximum of {max_size_mb}MB")
    
    if not file.name.lower().endswith('.pdf'):
        raise ValueError("Only PDF files are supported")


def format_source_citation(source_id: str, chunk_index: int) -> str:
    """Format source citation for display.
    
    Args:
        source_id: Document source identifier
        chunk_index: Chunk index within document
    
    Returns:
        Formatted citation string
    """
    return f"[Source: {source_id}, Chunk: {chunk_index}]"

