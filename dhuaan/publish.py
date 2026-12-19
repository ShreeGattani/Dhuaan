"""Write JSON the website reads.

Files go to `site-data/<path>` in storage (served by the API on AWS) and, when
running on a laptop, also to `frontend/data/<path>` so the static site works
without any backend.
"""

from __future__ import annotations

import json
import os

from . import config, storage


def publish_site_json(path: str, obj) -> None:
    storage.put_json(f"site-data/{path}", obj)
    if not os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        local = config.ROOT / "frontend" / "data" / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(json.dumps(obj, separators=(",", ":"), default=str), encoding="utf-8")
