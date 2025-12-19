from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

_STORE_DIR = Path("store")
_STORE_DIR.mkdir(exist_ok=True)

def _path(user_id: str) -> Path:
    safe = "".join(ch for ch in user_id if ch.isalnum() or ch in ("-", "_"))
    return _STORE_DIR / f"{safe}.json"

def load_user(user_id: str) -> Dict[str, Any]:
    p = _path(user_id)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))

def save_user(user_id: str, data: Dict[str, Any]) -> None:
    p = _path(user_id)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
