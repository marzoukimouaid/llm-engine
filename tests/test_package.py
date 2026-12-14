from importlib.metadata import version

import llm_engine


def test_package_imports_with_its_installed_version() -> None:
    assert llm_engine.__version__ == version("llm-engine")
