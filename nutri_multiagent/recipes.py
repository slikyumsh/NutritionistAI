from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any

def load_recipes() -> List[Dict[str, Any]]:
    p = Path(__file__).parent / "data" / "recipes.json"
    return json.loads(p.read_text(encoding="utf-8"))

def filter_recipes(recipes: List[Dict[str, Any]], avoid_tags: List[str]) -> List[Dict[str, Any]]:
    avoid = set(t.lower() for t in avoid_tags)
    out = []
    for r in recipes:
        tags = set(t.lower() for t in r.get("tags", []))
        if tags & avoid:
            continue
        out.append(r)
    return out
