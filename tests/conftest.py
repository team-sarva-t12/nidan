"""Isolate the test suite from a developer's local configuration before any nidan module is imported.

nidan.config.settings builds a module-level Settings at import time, which would read a real .env
(API keys, a hosted provider) and let tests make network calls. The suite must run with no keys and
no network (baseline section 10), so .env loading is switched off and any key variables are removed.
"""

from __future__ import annotations

import os

os.environ["NIDAN_ENV_FILE"] = ""
for _name in [name for name in os.environ if name.startswith("NIDAN_") and name.endswith(("_API_KEY", "_SECRET_KEY"))]:
    del os.environ[_name]
