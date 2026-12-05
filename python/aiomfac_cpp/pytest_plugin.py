"""pytest plugin: run a test suite (e.g. aiomfac-python's) with the C++ core.  usage: pytest -p aiomfac_cpp.pytest_plugin"""
from .patch import install

install()


def pytest_report_header(config):
    return "aiomfac_cpp: aiomfac_py.ActivityModel uses the C++ core"
