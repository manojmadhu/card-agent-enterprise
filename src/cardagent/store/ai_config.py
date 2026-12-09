"""AI classification config in Qdrant: one point in the families collection (kind=ai_config).

Every write bumps the store revision, so every replica / worker picks the change up within
qdrant.refresh_seconds (the same mechanism as runtime settings and card changes).
The secret key is stored in the point payload; Qdrant itself is private and API-key protected, and the
API never returns the key (see ai.config.public_view).
"""
from __future__ import annotations

import logging
import uuid

from pydantic import ValidationError

from ..ai.config import AiConfig

log = logging.getLogger(__name__)
_NS = uuid.UUID("6f1c3f7e-2b7a-4c55-9d0e-6a1f2c9b8e01")      # same namespace as runtime_settings
AI_CONFIG_ID = str(uuid.uuid5(_NS, "__ai_config__"))


class AiConfigStore:
    def __init__(self, card_store):
        self.cs = card_store

    def get(self) -> AiConfig:
        r = self.cs.client.retrieve(self.cs.fams_col, [AI_CONFIG_ID], with_payload=True)
        raw = (r[0].payload.get("config") or {}) if r else {}
        try:
            return AiConfig.model_validate(raw)
        except ValidationError as e:                           # stored by an older/newer version
            log.error("ignoring invalid AI config in Qdrant (AI switched off): %s", e)
            return AiConfig()

    def put(self, cfg: AiConfig, updated_by: str = "api") -> AiConfig:
        from .qdrant_store import _now
        with self.cs._write_lock:
            self.cs.client.upsert(self.cs.fams_col, [self.cs.m.PointStruct(
                id=AI_CONFIG_ID, vector={},
                payload={"kind": "ai_config", "config": cfg.model_dump(), "updated_at": _now(),
                         "updated_by": updated_by})])
            self.cs.bump_revision()
        return cfg

    def updated_at(self) -> str | None:
        r = self.cs.client.retrieve(self.cs.fams_col, [AI_CONFIG_ID], with_payload=["updated_at"])
        return r[0].payload.get("updated_at") if r else None
