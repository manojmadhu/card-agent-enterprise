"""Webhook config in Qdrant (families collection, kind=webhook_config) and the delivery log
(<prefix>_webhook_deliveries: one point per delivery, newest first, capped)."""
from __future__ import annotations

import logging
import threading
import time
import uuid

from pydantic import ValidationError

from .config import WebhookConfig

log = logging.getLogger(__name__)
_NS = uuid.UUID("6f1c3f7e-2b7a-4c55-9d0e-6a1f2c9b8e01")      # same namespace as the other config points
WEBHOOK_CONFIG_ID = str(uuid.uuid5(_NS, "__webhook_config__"))


class WebhookStore:
    """get() is cached for ttl seconds (qdrant.refresh_seconds), so every replica picks a change up
    within that time without a read per validation."""

    def __init__(self, card_store, ttl: float = 5.0):
        self.cs, self.ttl = card_store, ttl
        self._cached: tuple[float, WebhookConfig] | None = None
        self._lock = threading.Lock()

    def get(self, fresh: bool = False) -> WebhookConfig:
        with self._lock:
            if not fresh and self._cached and time.monotonic() - self._cached[0] < self.ttl:
                return self._cached[1]
        r = self.cs.client.retrieve(self.cs.fams_col, [WEBHOOK_CONFIG_ID], with_payload=True)
        raw = (r[0].payload.get("config") or {}) if r else {}
        try:
            cfg = WebhookConfig.model_validate(raw)
        except ValidationError as e:
            log.error("ignoring invalid webhook config in Qdrant (webhook off): %s", e)
            cfg = WebhookConfig()
        with self._lock:
            self._cached = (time.monotonic(), cfg)
        return cfg

    def put(self, cfg: WebhookConfig, updated_by: str = "api") -> WebhookConfig:
        from ..store.qdrant_store import _now
        with self.cs._write_lock:
            self.cs.client.upsert(self.cs.fams_col, [self.cs.m.PointStruct(
                id=WEBHOOK_CONFIG_ID, vector={},
                payload={"kind": "webhook_config", "config": cfg.model_dump(), "updated_at": _now(),
                         "updated_by": updated_by})])
        with self._lock:
            self._cached = (time.monotonic(), cfg)
        return cfg

    def updated_at(self) -> str | None:
        r = self.cs.client.retrieve(self.cs.fams_col, [WEBHOOK_CONFIG_ID], with_payload=["updated_at"])
        return r[0].payload.get("updated_at") if r else None


class DeliveryLog:
    """Recent deliveries in Qdrant, shared by every worker and replica. Holds no result data: ids,
    status, HTTP code, timing and the error only."""

    def __init__(self, card_store, keep: int = 1000):
        self.cs, self.keep = card_store, keep
        self.col = f"{card_store.cfg.collection_prefix}_webhook_deliveries"
        self._ready = False
        self._writes = 0
        self._lock = threading.Lock()

    def _ensure(self):
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            c, m = self.cs.client, self.cs.m
            if not c.collection_exists(self.col):
                c.create_collection(self.col, vectors_config={})
                try:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        c.create_payload_index(self.col, "ts", m.PayloadSchemaType.FLOAT)
                except Exception as e:                       # noqa: BLE001 - an index is an optimisation
                    log.warning("webhook log index not created: %s", e)
            self._ready = True

    def write(self, rec: dict) -> None:
        try:
            self._ensure()
            self.cs.client.upsert(self.col, [self.cs.m.PointStruct(id=rec["id_uuid"], vector={},
                                                                   payload={k: v for k, v in rec.items() if k != "id_uuid"})])
            self._writes += 1
            if self._writes % 50 == 0:
                self.prune()
        except Exception as e:                               # noqa: BLE001 - the log must never break a delivery
            log.warning("webhook delivery log not written: %s", e)

    def prune(self) -> None:
        c, m = self.cs.client, self.cs.m
        n = c.count(self.col, exact=True).count
        if n <= self.keep:
            return
        old, _ = c.scroll(self.col, limit=n - self.keep, order_by=m.OrderBy(key="ts", direction=m.Direction.ASC))
        c.delete(self.col, points_selector=m.PointIdsList(points=[p.id for p in old]))

    def list(self, limit: int = 50, state: str | None = None) -> list[dict]:
        self._ensure()
        c, m = self.cs.client, self.cs.m
        flt = m.Filter(must=[m.FieldCondition(key="state", match=m.MatchValue(value=state))]) if state else None
        pts, _ = c.scroll(self.col, limit=limit, scroll_filter=flt, with_payload=True,
                          order_by=m.OrderBy(key="ts", direction=m.Direction.DESC))
        return [p.payload for p in pts]

    def get(self, delivery_id: str) -> dict | None:
        self._ensure()
        pid = str(uuid.uuid5(_NS, delivery_id))
        r = self.cs.client.retrieve(self.col, [pid], with_payload=True)
        return r[0].payload if r else None

    @staticmethod
    def point_id(delivery_id: str) -> str:
        return str(uuid.uuid5(_NS, delivery_id))
