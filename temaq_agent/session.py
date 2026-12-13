"""Session persistence (JSON files in TEMAQ_HOME/sessions)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import SESSIONS_DIR


@dataclass
class Session:
    id: str
    created_at: str
    agent: str
    messages: List[Dict[str, Any]] = field(default_factory=list)
    todos: List[Dict[str, Any]] = field(default_factory=list)
    workdir: str = "."

    @classmethod
    def new(cls, agent_name: str, workdir: Path) -> "Session":
        sid = hashlib.sha1(
            f"{time.time()}-{agent_name}-{workdir}".encode()
        ).hexdigest()[:12]
        return cls(
            id=sid,
            created_at=datetime.now().isoformat(timespec="seconds"),
            agent=agent_name,
            workdir=str(workdir),
            messages=[],
            todos=[],
        )

    @classmethod
    def load(cls, sid: str) -> Optional["Session"]:
        path = SESSIONS_DIR / f"{sid}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(**data)
        except Exception:
            return None

    def save(self) -> None:
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        path = SESSIONS_DIR / f"{self.id}.json"
        path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def add(self, role: str, content: Any, **extra) -> None:
        msg = {"role": role, "content": content}
        msg.update(extra)
        self.messages.append(msg)

    @staticmethod
    def list_all() -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if not SESSIONS_DIR.exists():
            return out
        for p in sorted(
            SESSIONS_DIR.glob("*.json"),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        ):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append({
                    "id": d["id"],
                    "agent": d.get("agent", "?"),
                    "created_at": d.get("created_at", "?"),
                    "messages": len(d.get("messages", [])),
                    "preview": (
                        d.get("messages", [{}])[0].get("content", "")[:60]
                        if d.get("messages") else ""
                    ),
                })
            except Exception:
                continue
        return out
