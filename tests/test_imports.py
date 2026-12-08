import importlib

import pytest


@pytest.mark.parametrize("name", ["harness", "evo", "eval"])
def test_package_imports(name):
    module = importlib.import_module(name)
    assert module.__file__ is not None
    assert "src" in module.__file__
