import os

import pytest

pytest_plugins = ["patina.testing.pytest_plugin", "pytester"]

SLOW = os.environ.get("PATINA_SLOW") == "1"


def pytest_collection_modifyitems(config, items):
    if SLOW:
        return
    skip = pytest.mark.skip(reason="4K sizes: set PATINA_SLOW=1")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
