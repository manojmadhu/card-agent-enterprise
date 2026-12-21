"""Custom rules in Qdrant: one point in the families collection (kind=custom_rules).

Every write bumps the store revision, so every replica / worker picks the change up within
qdrant.refresh_seconds (the same mechanism as the AI config and runtime settings).
"""
from __future__ import annotations

import logging
import uuid

from pydantic import ValidationError

from ..custom_rules.config import CustomRulesConfig

log = logging.getLogger(__name__)
_NS = uuid.UUID("6f1c3f7e-2b7a-4c55-9d0e-6a1f2c9b8e01")      # same namespace as runtime_settings
CUSTOM_RULES_ID = str(uuid.uuid5(_NS, "__custom_rules__"))


class CustomRulesStore:
    def __init__(self, card_store):
        self.cs = card_store

    def _point(self, payload=True):
        r = self.cs.client.retrieve(self.cs.fams_col, [CUSTOM_RULES_ID], with_payload=payload)
        return r[0].payload if r else None

    def get(self) -> CustomRulesConfig:
        p = self._point()
        if not p:
            return CustomRulesConfig()                           # defaults: the three expectation checks
        try:
            return CustomRulesConfig.model_validate(p.get("config") or {})
        except ValidationError as e:                             # stored by an older/newer version
            log.error("ignoring invalid custom rules in Qdrant (custom rules off): %s", e)
            return CustomRulesConfig(enabled=False, rules=[])

    def put(self, cfg: CustomRulesConfig, updated_by: str = "api") -> CustomRulesConfig:
        from .qdrant_store import _now
        with self.cs._write_lock:
            self.cs.client.upsert(self.cs.fams_col, [self.cs.m.PointStruct(
                id=CUSTOM_RULES_ID, vector={},
                payload={"kind": "custom_rules", "config": cfg.model_dump(), "updated_at": _now(),
                         "updated_by": updated_by})])
            self.cs.bump_revision()
        return cfg

    def reset(self, updated_by: str = "api") -> CustomRulesConfig:
        with self.cs._write_lock:
            self.cs.client.delete(self.cs.fams_col, points_selector=self.cs.m.PointIdsList(points=[CUSTOM_RULES_ID]))
            self.cs.bump_revision()
        return CustomRulesConfig()

    def updated_at(self) -> str | None:
        p = self._point(["updated_at"])
        return p.get("updated_at") if p else None
