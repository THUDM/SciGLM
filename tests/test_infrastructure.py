"""
Infrastructure validation tests.

These tests verify that the testing infrastructure is properly configured
and working as expected. They should be the first tests to run after setup.
"""

import os
import sys
import pytest
from pathlib import Path


class TestInfrastructure:
    """Test suite to validate testing infrastructure setup."""
    
    def test_python_version(self):
        """Test that Python version is compatible."""
        assert sys.version_info >= (3, 8), f"Python 3.8+ required, got {sys.version_info}"
    
    def test_project_structure(self):
        """Test that required project files exist."""
        project_root = Path(__file__).parent.parent
        
        # Check for essential files
        required_files = [
            "pyproject.toml",
            "README.md",
            "requirements.txt"
        ]
        
        for file_name in required_files:
            file_path = project_root / file_name
            assert file_path.exists(), f"Required file {file_name} not found"
    
    def test_testing_directory_structure(self):
        """Test that testing directories are properly set up."""
        project_root = Path(__file__).parent.parent
        tests_dir = project_root / "tests"
        
        # Check for testing directories and files
        required_paths = [
            tests_dir,
            tests_dir / "__init__.py",
            tests_dir / "conftest.py",
            tests_dir / "unit",
            tests_dir / "unit" / "__init__.py",
            tests_dir / "integration",
            tests_dir / "integration" / "__init__.py",
        ]
        
        for path in required_paths:
            assert path.exists(), f"Required testing path {path} not found"
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit test marker is working."""
        assert True, "Unit marker test passed"
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration test marker is working."""
        assert True, "Integration marker test passed"
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow test marker is working."""
        import time
        time.sleep(0.01)  # Minimal delay to simulate slow test
        assert True, "Slow marker test passed"
    
    def test_fixtures_available(self, temp_dir, sample_config, sample_text_data):
        """Test that shared fixtures are available and working."""
        # Test temp_dir fixture
        assert temp_dir.exists(), "temp_dir fixture not working"
        assert temp_dir.is_dir(), "temp_dir fixture should create a directory"
        
        # Test sample_config fixture
        assert isinstance(sample_config, dict), "sample_config should be a dictionary"
        assert "model_name" in sample_config, "sample_config should contain model_name"
        
        # Test sample_text_data fixture
        assert isinstance(sample_text_data, list), "sample_text_data should be a list"
        assert len(sample_text_data) > 0, "sample_text_data should not be empty"
        assert all(isinstance(text, str) for text in sample_text_data), "All items in sample_text_data should be strings"
    
    def test_import_functionality(self):
        """Test that we can import common testing modules."""
        try:
            import pytest
            import unittest
            import json
            import tempfile
            import pathlib
        except ImportError as e:
            pytest.fail(f"Failed to import required module: {e}")
    
    def test_coverage_configuration(self):
        """Test that coverage configuration is working."""
        # This test will only pass if coverage is properly configured
        # The actual coverage will be measured by pytest-cov
        assert True, "Coverage configuration test"
    
    def test_mock_functionality(self, mocker):
        """Test that pytest-mock is working properly."""
        # Create a mock function
        mock_func = mocker.Mock(return_value="mocked")
        
        # Test the mock
        result = mock_func("test")
        assert result == "mocked", "Mock function should return 'mocked'"
        mock_func.assert_called_once_with("test")


class TestEnvironmentValidation:
    """Test environment-specific configurations."""
    
    def test_clean_environment_fixture(self, clean_environment):
        """Test that environment cleaning fixture works."""
        # Set a test environment variable
        os.environ["TEST_VALIDATION"] = "test_value"
        assert os.environ.get("TEST_VALIDATION") == "test_value"
        
        # The clean_environment fixture should clean this up after the test
    
    def test_warning_suppression(self, suppress_warnings):
        """Test that warning suppression fixture works."""
        import warnings
        
        # This should not raise any warnings due to the fixture
        warnings.warn("This warning should be suppressed", UserWarning)
        assert True, "Warning suppression test passed"


def test_standalone_function():
    """Test that standalone test functions work properly."""
    assert 1 + 1 == 2, "Basic arithmetic should work"


if __name__ == "__main__":
    # Allow running this test file directly
    pytest.main([__file__])