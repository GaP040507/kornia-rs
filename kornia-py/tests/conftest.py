"""Shared test configuration and fixtures."""
from pathlib import Path

# Shared test data directory used across all kornia-py tests
DATA_DIR = Path(__file__).parents[2] / "tests" / "data"
