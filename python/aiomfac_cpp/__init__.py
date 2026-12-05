"""C++ core for aiomfac_py.

    import aiomfac_cpp
    aiomfac_cpp.install()      # from now on every aiomfac_py.ActivityModel uses the C++ core

or use ``aiomfac_cpp.CoreModel`` directly. Set the environment variable ``AIOMFAC_CPP=1`` and import
``aiomfac_cpp.auto`` (or run pytest with ``-p aiomfac_cpp.pytest_plugin``) to install it automatically.
"""
from ._core import AiomfacGFE, CoreModel, LRTerms, MRTerms, SRTerms, SpeciesModel, solve_pep_gfe  # noqa: F401
from .patch import install, installed, species_model, uninstall  # noqa: F401

__version__ = "0.1.0"
