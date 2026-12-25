"""Webhook configuration (stored in Qdrant, edited in the console / PATCH /v1/webhook)."""
from __future__ import annotations

import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

STATUSES = ("ACCEPT", "REVIEW", "REJECT")
HEADER_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}$")          # an HTTP header name (token)


class WebhookConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    url: str = Field("", max_length=2000)              # http(s)://host[:port]/path, POST
    auth_header: str = "X-API-Key"                     # header that carries the key ("Authorization" works too)
    auth_prefix: str = Field("", max_length=32)        # e.g. "Bearer " for Authorization: Bearer <key>
    api_key: str = Field("", max_length=4096)          # write-only through the API
    timeout_s: float = Field(10, ge=1, le=60)
    retries: int = Field(3, ge=0, le=5)                # extra attempts after the first (network error, 429, 5xx)
    statuses: list[Literal["ACCEPT", "REVIEW", "REJECT"]] = Field(default_factory=lambda: list(STATUSES))

    @field_validator("url")
    @classmethod
    def _url(cls, v: str) -> str:
        v = v.strip()
        if not v:
            return v
        u = urlsplit(v)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("url: an http:// or https:// address")
        if u.username or u.password:
            raise ValueError("url: no user name or password in the address; use the API key")
        return v

    @field_validator("auth_header")
    @classmethod
    def _header(cls, v: str) -> str:
        v = v.strip() or "X-API-Key"
        if not HEADER_RE.match(v):
            raise ValueError("auth_header: an HTTP header name, e.g. X-API-Key or Authorization")
        return v

    @field_validator("statuses")
    @classmethod
    def _statuses(cls, v: list[str]) -> list[str]:
        v = [s for s in STATUSES if s in v]                 # canonical order, no duplicates
        if not v:
            raise ValueError("statuses: at least one of ACCEPT, REVIEW, REJECT")
        return v

    @model_validator(mode="after")
    def _enabled_needs_url(self):
        if self.enabled and not self.url:
            raise ValueError("url: required to switch the webhook on")
        return self


def public_view(cfg: WebhookConfig) -> dict:
    """The config as the API returns it: the key replaced by api_key_set / api_key_hint (last 4)."""
    d = cfg.model_dump()
    key = d.pop("api_key")
    d["api_key_set"] = bool(key)
    d["api_key_hint"] = f"…{key[-4:]}" if len(key) >= 8 else ("set" if key else None)
    return d


def safe_url(url: str) -> str:
    """The address without its query string (it may carry a token), for logs and the delivery list."""
    u = urlsplit(url)
    return f"{u.scheme}://{u.netloc}{u.path}" + ("?…" if u.query else "")
