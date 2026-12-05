"""``import aiomfac_cpp.auto`` installs the C++ core unless the environment variable AIOMFAC_CPP is "0"."""
import os

if os.environ.get("AIOMFAC_CPP", "1") != "0":
    from .patch import install

    install()
