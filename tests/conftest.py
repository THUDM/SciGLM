"""
Shared pytest fixtures for the SciGLM project.

This module contains common fixtures that can be used across all test files.
"""

import os
import tempfile
import shutil
from pathlib import Path
from typing import Generator, Dict, Any
import pytest


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """
    Create a temporary directory for testing.
    
    Yields:
        Path: Path to the temporary directory
    """
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def temp_file() -> Generator[Path, None, None]:
    """
    Create a temporary file for testing.
    
    Yields:
        Path: Path to the temporary file
    """
    temp_fd, temp_path = tempfile.mkstemp()
    temp_file_path = Path(temp_path)
    try:
        os.close(temp_fd)
        yield temp_file_path
    finally:
        if temp_file_path.exists():
            temp_file_path.unlink()


@pytest.fixture
def sample_config() -> Dict[str, Any]:
    """
    Provide a sample configuration dictionary for testing.
    
    Returns:
        Dict[str, Any]: Sample configuration
    """
    return {
        "model_name": "test_model",
        "max_length": 512,
        "temperature": 0.7,
        "batch_size": 4,
        "learning_rate": 1e-5,
        "epochs": 3,
        "save_path": "/tmp/test_model",
        "device": "cpu"
    }


@pytest.fixture
def sample_text_data() -> list[str]:
    """
    Provide sample text data for testing.
    
    Returns:
        list[str]: List of sample text strings
    """
    return [
        "This is a sample text for testing purposes.",
        "Another example of text data used in tests.",
        "Scientific text about machine learning and AI.",
        "Test data for natural language processing tasks."
    ]


@pytest.fixture
def mock_model_config() -> Dict[str, Any]:
    """
    Provide mock model configuration for testing.
    
    Returns:
        Dict[str, Any]: Mock model configuration
    """
    return {
        "vocab_size": 50000,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 512,
        "type_vocab_size": 2,
        "initializer_range": 0.02,
        "layer_norm_eps": 1e-12,
        "pad_token_id": 0,
        "position_embedding_type": "absolute",
        "use_cache": True,
        "classifier_dropout": None,
    }


@pytest.fixture(autouse=True)
def clean_environment():
    """
    Clean up environment variables before and after each test.
    
    This fixture automatically runs for every test to ensure a clean environment.
    """
    # Store original environment
    original_env = dict(os.environ)
    
    # Clean up test-related environment variables
    test_vars = [var for var in os.environ.keys() if var.startswith('TEST_')]
    for var in test_vars:
        os.environ.pop(var, None)
    
    yield
    
    # Restore original environment
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture
def mock_dataset_path(temp_dir: Path) -> Path:
    """
    Create a mock dataset file for testing.
    
    Args:
        temp_dir: Temporary directory fixture
        
    Returns:
        Path: Path to the mock dataset file
    """
    dataset_file = temp_dir / "mock_dataset.json"
    mock_data = [
        {"input": "What is AI?", "output": "AI stands for Artificial Intelligence."},
        {"input": "Explain machine learning.", "output": "Machine learning is a subset of AI."},
        {"input": "What is deep learning?", "output": "Deep learning uses neural networks."}
    ]
    
    import json
    with open(dataset_file, 'w', encoding='utf-8') as f:
        json.dump(mock_data, f, ensure_ascii=False, indent=2)
    
    return dataset_file


@pytest.fixture
def suppress_warnings():
    """
    Suppress common warnings during testing.
    """
    import warnings
    
    # Suppress specific warnings that commonly appear during testing
    warnings.filterwarnings("ignore", category=UserWarning, module="transformers")
    warnings.filterwarnings("ignore", category=FutureWarning, module="torch")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    
    yield
    
    # Reset warning filters
    warnings.resetwarnings()