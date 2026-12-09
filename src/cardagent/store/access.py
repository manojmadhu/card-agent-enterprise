"""API keys for the validation endpoints, stored in Qdrant (one point, kind=access).

- Keys are random (`cak_` + 43 URL-safe characters, 256 bits) and shown ONCE when created.
  Only their SHA-256 hash, an id, a name and a short prefix are stored.
- `require_api_key` switches enforcement on. It is off by default so existing clients keep working;
  create keys, hand them out, then switch it on. The admin token is always accepted as well.
- Changes bump the store revision: every replica applies a new key, a revoked key or the switch
  within qdrant.refresh_seconds.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass, field

_NS = uuid.UUID("6f1c3f7e-2b7a-4c55-9d0e-6a1f2c9b8e01")
ACCESS_ID = str(uuid.uuid5(_NS, "__access__"))
KEY_PREFIX = "cak_"
MAX_KEYS = 200


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass
class Access:
    require_api_key: bool = False
    keys: list[dict] = field(default_factory=list)          # {id, name, prefix, hash, created_at, created_by}

    def match(self, presented: str) -> str | None:
        """Id of the key, or None. Constant-time comparison per stored hash."""
        if not presented:
            return None
        h = hash_key(presented)
        found = None
        for k in self.keys:
            if hmac.compare_digest(h, k["hash"]):
                found = k["id"]
        return found

    def public(self) -> dict:
        return {"require_api_key": self.require_api_key,
                "keys": [{x: k.get(x) for x in ("id", "name", "prefix", "created_at", "created_by")} for k in self.keys]}


class AccessStore:
    def __init__(self, card_store):
        self.cs = card_store

    def get(self) -> Access:
        r = self.cs.client.retrieve(self.cs.fams_col, [ACCESS_ID], with_payload=True)
        p = r[0].payload if r else {}
        return Access(bool(p.get("require_api_key", False)), list(p.get("keys") or []))

    def _put(self, acc: Access) -> Access:
        from .qdrant_store import _now
        with self.cs._write_lock:
            self.cs.client.upsert(self.cs.fams_col, [self.cs.m.PointStruct(
                id=ACCESS_ID, vector={},
                payload={"kind": "access", "require_api_key": acc.require_api_key, "keys": acc.keys,
                         "updated_at": _now()})])
            self.cs.bump_revision()
        return acc

    def set_required(self, required: bool) -> Access:
        acc = self.get()
        acc.require_api_key = required
        return self._put(acc)

    def create_key(self, name: str, created_by: str = "api") -> tuple[str, dict]:
        from .qdrant_store import _now
        acc = self.get()
        if len(acc.keys) >= MAX_KEYS:
            raise ValueError(f"at most {MAX_KEYS} API keys; revoke unused ones first")
        key = KEY_PREFIX + secrets.token_urlsafe(32)
        rec = {"id": uuid.uuid4().hex[:12], "name": name, "prefix": key[:8], "hash": hash_key(key),
               "created_at": _now(), "created_by": created_by}
        acc.keys.append(rec)
        self._put(acc)
        return key, {k: rec[k] for k in ("id", "name", "prefix", "created_at", "created_by")}

    def revoke(self, key_id: str) -> bool:
        acc = self.get()
        keep = [k for k in acc.keys if k["id"] != key_id]
        if len(keep) == len(acc.keys):
            return False
        acc.keys = keep
        self._put(acc)
        return True
