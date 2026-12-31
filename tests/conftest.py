import pytest

from formation_rag.config import CATALOGUE_DIR
from formation_rag.parsing import load_catalogue


@pytest.fixture(scope="session")
def courses():
    return load_catalogue(CATALOGUE_DIR)
