"""API keys for the validation endpoints (POST /v1/cards/validate and /v1/cards/validate/stream).

GET    /v1/access                 whether a key is required, and the keys (no secrets)
PATCH  /v1/access                 {"require_api_key": true|false}
POST   /v1/access/keys            {"name": "pos-terminals"} -> the new key, shown ONCE
DELETE /v1/access/keys/{key_id}   revoke a key

Clients send the key in the X-API-Key header. The admin token (X-Admin-Token) is accepted too.
Enforcement is off until switched on, so existing clients keep working while keys are handed out.
"""
from __future__ import annotations

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import BaseModel, Field

from ...agent import CardAgent
from ..deps import agent, audit, require_admin

router = APIRouter(prefix="/v1/access", tags=["access"], dependencies=[Depends(require_admin)])


class NewKey(BaseModel):
    name: str = Field(..., min_length=1, max_length=80, description="who / what uses it, e.g. pos-terminals")


def _view(a: CardAgent) -> dict:
    return {**a.access_store.get().public(), "header": "X-API-Key",
            "applies_to": ["POST /v1/cards/validate", "POST /v1/cards/validate/stream"]}


@router.get("")
def get_access(a: CardAgent = Depends(agent)):
    return _view(a)


@router.patch("")
def patch_access(body: dict = Body(..., examples=[{"require_api_key": True}]), a: CardAgent = Depends(agent)):
    if set(body) != {"require_api_key"} or not isinstance(body["require_api_key"], bool):
        raise HTTPException(422, 'body must be {"require_api_key": true} or {"require_api_key": false}')
    acc = a.access_store.get()
    if body["require_api_key"] and not acc.keys:
        raise HTTPException(422, "create at least one API key before requiring one (POST /v1/access/keys)")
    a.access_store.set_required(body["require_api_key"])
    a.reload()
    audit("patch_access", require_api_key=body["require_api_key"])
    return _view(a)


@router.post("/keys", status_code=201)
def create_key(body: NewKey, a: CardAgent = Depends(agent)):
    try:
        key, rec = a.access_store.create_key(body.name.strip())
    except ValueError as e:
        raise HTTPException(422, str(e))
    a.reload()
    audit("create_api_key", key_id=rec["id"], name=rec["name"])
    return {**rec, "key": key, "note": "store this key now: it is not shown again"}


@router.delete("/keys/{key_id}")
def revoke_key(key_id: str, a: CardAgent = Depends(agent)):
    acc = a.access_store.get()
    if acc.require_api_key and len(acc.keys) == 1 and acc.keys[0]["id"] == key_id:
        raise HTTPException(409, "this is the last key while keys are required: switch require_api_key off first, "
                                 "or create another key")
    if not a.access_store.revoke(key_id):
        raise HTTPException(404, f"no API key {key_id}")
    a.reload()
    audit("revoke_api_key", key_id=key_id)
    return _view(a)
