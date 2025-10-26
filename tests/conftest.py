from __future__ import annotations

from pathlib import Path

import pytest

from bucketroll.book import Book
from bucketroll.generate import write


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One seeded 20,000-loan book for every statistical check."""
    out = tmp_path_factory.mktemp("book20k")
    write(out, 20000, 31)
    return out


@pytest.fixture(scope="session")
def book(data_dir: Path) -> Book:
    return Book.load(data_dir)
