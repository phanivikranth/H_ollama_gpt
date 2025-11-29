"""Unit tests for utility functions."""
import pytest

from utils import count_tokens, sanitize_input, truncate_context, validate_file_upload


def test_sanitize_input_valid():
    """Test sanitization of valid input."""
    text = "This is a valid question?"
    result = sanitize_input(text)
    assert result == text.strip()


def test_sanitize_input_removes_script_tags():
    """Test that script tags are removed."""
    text = "Hello <script>alert('xss')</script> world"
    result = sanitize_input(text)
    assert "<script>" not in result
    assert "alert" not in result


def test_sanitize_input_max_length():
    """Test that max length is enforced."""
    text = "a" * 20000
    with pytest.raises(ValueError, match="exceeds maximum length"):
        sanitize_input(text, max_length=10000)


def test_sanitize_input_empty():
    """Test that empty input raises error."""
    with pytest.raises(ValueError):
        sanitize_input("")
    
    with pytest.raises(ValueError):
        sanitize_input("   ")


def test_count_tokens():
    """Test token counting."""
    text = "Hello world"
    tokens = count_tokens(text)
    assert isinstance(tokens, int)
    assert tokens > 0


def test_truncate_context_short():
    """Test truncation with short context."""
    text = "Short text"
    result = truncate_context(text, max_tokens=100)
    assert result == text


def test_truncate_context_long():
    """Test truncation with long context."""
    text = "word " * 1000
    result = truncate_context(text, max_tokens=100)
    assert len(result) < len(text)
    assert count_tokens(result) <= 100

