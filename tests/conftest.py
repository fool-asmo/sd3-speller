import pytest

from sd3_speller.generate import GenConfig, load_pipeline

TINY_MODEL = "hf-internal-testing/tiny-sd3-pipe"


@pytest.fixture(scope="session")
def tiny_model():
    return TINY_MODEL


@pytest.fixture(scope="session")
def tiny_pipe():
    return load_pipeline(GenConfig(model=TINY_MODEL), "cpu")


@pytest.fixture
def fresh_tiny_pipe():
    return load_pipeline(GenConfig(model=TINY_MODEL), "cpu")
