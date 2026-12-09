"""API keys on the validation endpoints: off by default, keys shown once, enforcement, revocation."""
from __future__ import annotations

from . import cards
from .conftest import ADMIN, validate


def photo(seed=31):
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), seed))


def post(c, headers=None, request_id=None, stream=False):
    data = {"request_id": request_id} if request_id else {}
    return c.post("/v1/cards/validate" + ("/stream" if stream else ""),
                  files={"image": ("p.jpg", photo(), "image/jpeg")}, data=data, headers=headers or {})


def test_open_by_default_and_admin_only_management(loaded):
    assert post(loaded).status_code == 200                      # existing clients keep working
    assert loaded.get("/v1/access").status_code == 401
    view = loaded.get("/v1/access", headers=ADMIN).json()
    assert view["require_api_key"] is False and view["keys"] == [] and view["header"] == "X-API-Key"
    r = loaded.patch("/v1/access", json={"require_api_key": True}, headers=ADMIN)
    assert r.status_code == 422 and "create at least one" in r.text


def test_keys_are_enforced_and_revocable(loaded):
    r = loaded.post("/v1/access/keys", json={"name": "pos-terminals"}, headers=ADMIN)
    assert r.status_code == 201
    k1 = r.json()
    assert k1["key"].startswith("cak_") and len(k1["key"]) > 40 and k1["prefix"] == k1["key"][:8]
    k2 = loaded.post("/v1/access/keys", json={"name": "mobile-app"}, headers=ADMIN).json()
    listing = loaded.get("/v1/access", headers=ADMIN).text
    assert k1["key"] not in listing and "hash" not in listing                  # shown once, never again

    assert loaded.patch("/v1/access", json={"require_api_key": True}, headers=ADMIN).status_code == 200
    try:
        assert post(loaded).status_code == 401
        assert post(loaded, {"X-API-Key": "cak_wrong"}).status_code == 401
        assert post(loaded, {"X-API-Key": k1["key"]}).status_code == 200
        assert post(loaded, ADMIN).status_code == 200                           # the console's admin token
        assert post(loaded, stream=True).status_code == 401
        assert post(loaded, {"X-API-Key": k2["key"]}, stream=True).status_code == 200
        assert loaded.get("/health/live").status_code == 200                    # health stays open

        # the idempotency cache is per client: the same request_id from another key is a new request
        a = post(loaded, {"X-API-Key": k1["key"]}, request_id="same-id").json()
        b = post(loaded, {"X-API-Key": k2["key"]}, request_id="same-id").json()
        assert a["run_id"] != b["run_id"]
        assert post(loaded, {"X-API-Key": k1["key"]}, request_id="same-id").json()["run_id"] == a["run_id"]

        assert loaded.delete(f"/v1/access/keys/{k1['id']}", headers=ADMIN).status_code == 200
        assert post(loaded, {"X-API-Key": k1["key"]}).status_code == 401        # revoked
        assert post(loaded, {"X-API-Key": k2["key"]}).status_code == 200
        r = loaded.delete(f"/v1/access/keys/{k2['id']}", headers=ADMIN)
        assert r.status_code == 409                                             # would lock every client out
        assert loaded.delete("/v1/access/keys/nope", headers=ADMIN).status_code == 404
    finally:
        loaded.patch("/v1/access", json={"require_api_key": False}, headers=ADMIN)
    assert post(loaded).status_code == 200
