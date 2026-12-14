import os

import pytest

from motion_polish import synthetic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CMU_DIR = os.path.join(ROOT, "data", "cmu")
UAL = os.path.join(ROOT, "demo", "assets", "quaternius_ual", "UAL1_Standard.glb")


def pytest_collection_modifyitems(config, items):
    run_cmu = os.environ.get("MOTION_POLISH_CMU") == "1"
    run_blender = os.environ.get("MOTION_POLISH_BLENDER_TESTS") == "1"
    for it in items:
        if "cmu" in it.keywords and not run_cmu:
            it.add_marker(pytest.mark.skip(reason="needs CMU data: python scripts/fetch_cmu.py, then MOTION_POLISH_CMU=1"))
        if "blender" in it.keywords and not run_blender:
            it.add_marker(pytest.mark.skip(reason="needs Blender: set MOTION_POLISH_BLENDER_TESTS=1 and MOTION_POLISH_BLENDER"))


@pytest.fixture(scope="session")
def walk():
    return synthetic.walk()


@pytest.fixture(scope="session")
def skeleton():
    return synthetic.humanoid()
