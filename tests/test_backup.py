"""Backup and restore of the Qdrant collections (/v1/backups). Nothing else changes: validation works
the same before a backup, after it, and after restoring the agent's own collections."""
from __future__ import annotations

import gzip
import io
import json

import pytest

from cardagent.api.deps import STATE
from cardagent.store import backup as B

from . import cards
from .conftest import ADMIN, validate


def good(seed=32):
    return cards.jpg(cards.photo(cards.render("ae.alpha", "blue", "MARIAM YOUSEF", "1876543210", "05/30"), seed))


@pytest.fixture(scope="module")
def names(loaded):
    a = STATE["agent"]
    p = a.store.cfg.collection_prefix
    return {"refs": a.store.refs_col, "fams": a.store.fams_col, "runs": f"{p}_runs", "evals": f"{p}_evaluations"}


def lines(raw: bytes) -> list[dict]:
    return [json.loads(x) for x in gzip.decompress(raw).decode().splitlines() if x.strip()]


def test_admin_only(loaded):
    assert loaded.get("/v1/backups").status_code == 401 or loaded.get("/v1/backups").status_code == 403
    assert loaded.get("/v1/backups/qdrant", headers={"X-Admin-Token": "wrong"}).status_code == 401


def test_connection_and_collections(loaded, names):
    r = loaded.get("/v1/backups/qdrant", headers=ADMIN).json()
    assert r["connected"] is True and r["mode"] == "in-process" and "api_key" not in json.dumps(r).replace("api_key_set", "")
    cols = {c["name"]: c for c in r["collections"]}
    assert {names["refs"], names["fams"], names["runs"], names["evals"]} <= set(cols)
    refs = cols[names["refs"]]
    assert refs["agent"] is True and refs["points"] > 0 and refs["vector_size"] == STATE["agent"].embedder.dim
    assert refs["vectors"] == "dense" and cols[names["fams"]]["vectors"] == "none"


def test_backup_download_and_file_format(loaded, names):
    assert validate(loaded, good()).json()["status"] == "ACCEPT"
    r = loaded.post("/v1/backups", json={"collections": [names["refs"], names["fams"]], "note": "before change"},
                    headers=ADMIN)
    assert r.status_code == 201, r.text
    b = r.json()
    assert B.ID_RE.match(b["id"]) and b["origin"] == "manual" and b["note"] == "before change"
    counts = {c["name"]: c["points"] for c in b["collections"]}
    q = {c["name"]: c["points"] for c in loaded.get("/v1/backups/qdrant", headers=ADMIN).json()["collections"]}
    assert counts == {names["refs"]: q[names["refs"]], names["fams"]: q[names["fams"]]}
    assert loaded.get("/v1/backups", headers=ADMIN).json()["items"][0]["id"] == b["id"]
    assert loaded.get(f"/v1/backups/{b['id']}", headers=ADMIN).json()["points"] == b["points"]

    d = loaded.get(f"/v1/backups/{b['id']}/download", headers=ADMIN)
    assert d.status_code == 200 and d.headers["content-type"] == "application/gzip"
    assert f"qdrant-{b['id']}.jsonl.gz" in d.headers["content-disposition"]
    recs = lines(d.content)
    assert recs[0]["type"] == "backup" and recs[0]["format"] == B.FORMAT and recs[0]["collections"] == [names["refs"], names["fams"]]
    col = next(x for x in recs if x["type"] == "collection" and x["name"] == names["refs"])
    assert col["vectors"]["single"]["size"] == STATE["agent"].embedder.dim and col["vectors"]["single"]["distance"] == "Cosine"
    pt = next(x for x in recs if x["type"] == "point" and x["c"] == names["refs"])
    assert "f32" in pt["v"] and pt["p"]["family"] in ("ae.alpha", "sa.beta")
    ends = {x["c"]: x["points"] for x in recs if x["type"] == "end"}
    assert ends == counts


def test_restore_into_new_collections_keeps_everything(loaded, names):
    a = STATE["agent"]
    b = loaded.post("/v1/backups", json={"collections": [names["refs"], names["fams"]]}, headers=ADMIN).json()
    targets = {names["refs"]: "copy_refs", names["fams"]: "copy_fams"}
    r = loaded.post(f"/v1/backups/{b['id']}/restore", json={"targets": targets}, headers=ADMIN)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["safety_backup"] is None and out["reloaded"] is None          # new names: nothing replaced or reloaded
    assert {d["target"]: d["points"] for d in out["restored"]} == {"copy_refs": b["collections"][0]["points"],
                                                                     "copy_fams": b["collections"][1]["points"]}
    c = a.store.client
    src, _ = c.scroll(names["refs"], limit=1000, with_vectors=True, with_payload=True)
    dst = {p.id: p for p in c.scroll("copy_refs", limit=1000, with_vectors=True, with_payload=True)[0]}
    assert len(src) == len(dst)
    for p in src:
        assert dst[p.id].payload == p.payload
        assert max(abs(x - y) for x, y in zip(dst[p.id].vector, p.vector)) < 1e-6
    hit = c.query_points("copy_refs", query=src[0].vector, limit=1).points[0]
    assert hit.id == src[0].id
    c.delete_collection("copy_refs")
    c.delete_collection("copy_fams")


def test_restore_over_the_agent_brings_a_deleted_card_back(loaded, names):
    b = loaded.post("/v1/backups", json={"collections": [names["refs"], names["fams"]]}, headers=ADMIN).json()
    assert loaded.delete("/v1/cards/sa.beta", headers=ADMIN).status_code == 200
    assert loaded.get("/v1/cards/sa.beta").status_code == 404
    r = loaded.post(f"/v1/backups/{b['id']}/restore", json={}, headers=ADMIN)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["reloaded"] and out["safety_backup"]["origin"] == "safety"
    assert {c["name"] for c in out["safety_backup"]["collections"]} == {names["refs"], names["fams"]}
    assert loaded.get("/v1/cards/sa.beta").status_code == 200                 # back, and served at once
    assert validate(loaded, good(seed=33)).json()["status"] == "ACCEPT"     # validation as before
    listed = {x["id"]: x for x in loaded.get("/v1/backups", headers=ADMIN).json()["items"]}
    assert out["safety_backup"]["id"] in listed


def test_upload_restores_on_another_server(loaded, names):
    b = loaded.post("/v1/backups", json={"collections": [names["fams"]]}, headers=ADMIN).json()
    raw = loaded.get(f"/v1/backups/{b['id']}/download", headers=ADMIN).content
    r = loaded.post("/v1/backups/upload", files={"file": ("x.jsonl.gz", raw, "application/gzip")},
                    data={"note": "from prod"}, headers=ADMIN)
    assert r.status_code == 201, r.text
    u = r.json()
    assert u["id"] != b["id"] and u["origin"] == "upload" and u["source_id"] == b["id"] and u["note"] == "from prod"
    assert u["collections"] == b["collections"]
    r = loaded.post(f"/v1/backups/{u['id']}/restore", json={"targets": {names["fams"]: "uploaded_fams"}}, headers=ADMIN)
    assert r.status_code == 200 and r.json()["restored"][0]["points"] == b["points"]
    STATE["agent"].store.client.delete_collection("uploaded_fams")


@pytest.mark.parametrize("payload,why", [
    (b"not gzip at all", "not a readable backup file"),
    (gzip.compress(b'{"type": "something"}\n'), "missing header"),
])
def test_upload_rejects_other_files(loaded, payload, why):
    r = loaded.post("/v1/backups/upload", files={"file": ("x.gz", payload, "application/gzip")}, headers=ADMIN)
    assert r.status_code == 422 and why in r.json()["detail"]


def test_upload_rejects_a_cut_off_file(loaded, names):
    b = loaded.post("/v1/backups", json={"collections": [names["refs"]]}, headers=ADMIN).json()
    raw = loaded.get(f"/v1/backups/{b['id']}/download", headers=ADMIN).content
    text = gzip.decompress(raw).decode().splitlines()
    cut = gzip.compress(("\n".join(text[: len(text) // 2]) + "\n").encode())
    r = loaded.post("/v1/backups/upload", files={"file": ("x.gz", cut, "application/gzip")}, headers=ADMIN)
    assert r.status_code == 422 and "incomplete" in r.json()["detail"]
    bad = gzip.compress(("\n".join(text[:-1] + [json.dumps({"type": "end", "c": names["refs"], "points": 1})]) + "\n").encode())
    assert loaded.post("/v1/backups/upload", files={"file": ("x.gz", bad, "application/gzip")},
                       headers=ADMIN).status_code == 422


def test_errors(loaded, names):
    assert loaded.post("/v1/backups", json={"collections": ["nope"]}, headers=ADMIN).status_code == 404
    assert loaded.post("/v1/backups", json={"collections": []}, headers=ADMIN).status_code == 422
    assert loaded.get("/v1/backups/bk_20260101-000000_abcdef", headers=ADMIN).status_code == 404
    assert loaded.get("/v1/backups/..%2F..%2Fetc", headers=ADMIN).status_code == 404
    assert loaded.delete("/v1/backups/bk_20260101-000000_abcdef", headers=ADMIN).status_code == 404
    b = loaded.post("/v1/backups", json={"collections": [names["fams"]]}, headers=ADMIN).json()
    rs = lambda body: loaded.post(f"/v1/backups/{b['id']}/restore", json=body, headers=ADMIN)  # noqa: E731
    assert rs({"collections": ["other"]}).status_code == 422
    assert rs({"targets": {names["fams"]: "bad name!"}}).status_code == 422
    assert rs({"targets": {"other": "x"}}).status_code == 422
    assert loaded.delete(f"/v1/backups/{b['id']}", headers=ADMIN).json() == {"deleted": b["id"]}
    assert loaded.get(f"/v1/backups/{b['id']}", headers=ADMIN).status_code == 404


def test_reference_vectors_of_another_size_need_force(loaded, names):
    from qdrant_client import models as m
    c = STATE["agent"].store.client
    c.create_collection("vec8", vectors_config=m.VectorParams(size=8, distance=m.Distance.COSINE))
    c.upsert("vec8", [m.PointStruct(id=1, vector=[1.0] * 8, payload={})])
    b = loaded.post("/v1/backups", json={"collections": ["vec8"]}, headers=ADMIN).json()
    r = loaded.post(f"/v1/backups/{b['id']}/restore", json={"targets": {"vec8": names["refs"]}}, headers=ADMIN)
    assert r.status_code == 409 and "force=true" in r.json()["detail"]
    assert c.count(names["refs"]).count > 1                                  # untouched
    c.delete_collection("vec8")


def test_one_at_a_time(loaded, names):
    assert B.BUSY.acquire(blocking=False)
    try:
        assert loaded.post("/v1/backups", json={"collections": [names["fams"]]}, headers=ADMIN).status_code == 409
    finally:
        B.BUSY.release()


def test_named_and_sparse_vectors_round_trip(tmp_path):
    from qdrant_client import QdrantClient, models as m
    c = QdrantClient(location=":memory:")
    c.create_collection("named", vectors_config={"a": m.VectorParams(size=3, distance=m.Distance.DOT),
                                                  "b": m.VectorParams(size=2, distance=m.Distance.EUCLID)},
                        sparse_vectors_config={"s": m.SparseVectorParams()})
    c.upsert("named", [m.PointStruct(id=7, vector={"a": [1.0, 2.0, 3.0], "b": [0.5, -1.0],
                                                     "s": m.SparseVector(indices=[1, 9], values=[0.2, 0.7])},
                                     payload={"x": "ü"})])
    st = B.BackupStore(c, tmp_path, "p")
    b = st.create(["named"])
    done = st.restore(b["id"], st.plan(b["id"], None, {"named": "named2"}))
    assert done == [{"name": "named", "target": "named2", "points": 1}]
    p = c.retrieve("named2", [7], with_vectors=True, with_payload=True)[0]
    assert p.payload == {"x": "ü"} and p.vector["a"] == [1.0, 2.0, 3.0] and p.vector["b"] == [0.5, -1.0]
    assert list(p.vector["s"].indices) == [1, 9]
    cfg = c.get_collection("named2").config.params
    assert cfg.vectors["a"].distance == m.Distance.DOT and "s" in cfg.sparse_vectors
    assert io.BytesIO(st.file(b["id"]).read_bytes()).read(2) == b"\x1f\x8b"   # gzip


def test_folder_not_writable_is_reported(loaded, names, monkeypatch, tmp_path):
    blocker = tmp_path / "a-file"                     # a folder under a file cannot be created, not even by root
    blocker.write_text("x")
    monkeypatch.setenv("CARDAGENT_BACKUP__STORE_DIR", str(blocker / "backups"))
    from cardagent.settings import get_settings
    get_settings.cache_clear()
    try:
        assert loaded.get("/v1/backups/qdrant", headers=ADMIN).json()["connected"] is True   # the page still works
        lst = loaded.get("/v1/backups", headers=ADMIN).json()
        assert lst["writable"] is False and lst["items"] == [] and "backups:/app/data/backups" in lst["problem"]
        r = loaded.post("/v1/backups", json={"collections": [names["fams"]]}, headers=ADMIN)
        assert r.status_code == 507 and "cannot write backups" in r.json()["detail"]
        up = loaded.post("/v1/backups/upload", files={"file": ("x.gz", b"x", "application/gzip")}, headers=ADMIN)
        assert up.status_code == 507
    finally:
        monkeypatch.delenv("CARDAGENT_BACKUP__STORE_DIR")
        get_settings.cache_clear()


def test_list_is_newest_first_within_one_second(loaded, names):
    ids = [loaded.post("/v1/backups", json={"collections": [names["fams"]]}, headers=ADMIN).json()["id"] for _ in range(4)]
    listed = [b["id"] for b in loaded.get("/v1/backups", headers=ADMIN).json()["items"]]
    assert listed[:4] == ids[::-1]


# ---- direct download (export) and restore from a file, nothing kept on the server

def _files(st_dir):
    from pathlib import Path
    p = Path(st_dir)
    return sorted(x.name for x in p.iterdir()) if p.is_dir() else []


def test_export_streams_a_backup_and_keeps_nothing(loaded, names):
    from cardagent.settings import get_settings
    store_dir = get_settings().backup.store_dir
    before, listed = _files(store_dir), loaded.get("/v1/backups", headers=ADMIN).json()["count"]
    r = loaded.post("/v1/backups/export", json={"collections": [names["refs"], names["fams"]], "note": "to my pc"},
                    headers=ADMIN)
    assert r.status_code == 200 and r.headers["content-type"] == "application/gzip"
    assert 'filename="qdrant-export-' in r.headers["content-disposition"]
    recs = lines(r.content)
    assert recs[0]["origin"] == "export" and recs[0]["note"] == "to my pc"
    q = {c["name"]: c["points"] for c in loaded.get("/v1/backups/qdrant", headers=ADMIN).json()["collections"]}
    assert {x["c"]: x["points"] for x in recs if x["type"] == "end"} == {names["refs"]: q[names["refs"]], names["fams"]: q[names["fams"]]}
    assert _files(store_dir) == before and loaded.get("/v1/backups", headers=ADMIN).json()["count"] == listed
    assert not B.BUSY.locked()                                                 # released after the stream
    assert loaded.post("/v1/backups/export", json={"collections": ["nope"]}, headers=ADMIN).status_code == 404
    assert loaded.post("/v1/backups/export", json={"collections": []}, headers=ADMIN).status_code == 422
    assert loaded.post("/v1/backups/export", json={"collections": [names["fams"]]}).status_code in (401, 403)


def test_restore_from_a_file_without_keeping_it(loaded, names, tmp_path, monkeypatch):
    from cardagent.settings import get_settings
    monkeypatch.setenv("CARDAGENT_BACKUP__TEMP_DIR", str(tmp_path / "hold"))
    get_settings.cache_clear()
    try:
        raw = loaded.post("/v1/backups/export", json={"collections": [names["refs"], names["fams"]]}, headers=ADMIN).content
        listed = loaded.get("/v1/backups", headers=ADMIN).json()["count"]
        r = loaded.post("/v1/backups/restore-file", files={"file": ("x.jsonl.gz", raw, "application/gzip")},
                        data={"collections": names["refs"], "targets": json.dumps({names["refs"]: "file_refs"})}, headers=ADMIN)
        assert r.status_code == 200, r.text
        out = r.json()
        assert out["restored"][0]["target"] == "file_refs" and out["safety_backup"] is None and out["reloaded"] is None
        assert out["file"]["origin"] == "export" and {c["name"] for c in out["file"]["collections"]} == {names["refs"], names["fams"]}
        assert loaded.get("/v1/backups", headers=ADMIN).json()["count"] == listed            # nothing listed
        assert _files(tmp_path / "hold") == []                                                # file not kept
        STATE["agent"].store.client.delete_collection("file_refs")

        # over the live data: deleted card back, safety backup on the server (kept by default)
        assert loaded.delete("/v1/cards/sa.beta", headers=ADMIN).status_code == 200
        r = loaded.post("/v1/backups/restore-file", files={"file": ("x.jsonl.gz", raw, "application/gzip")}, headers=ADMIN)
        assert r.status_code == 200, r.text
        assert r.json()["safety_backup"]["origin"] == "safety" and r.json()["reloaded"]
        assert loaded.get("/v1/cards/sa.beta").status_code == 200
        assert validate(loaded, good(seed=34)).json()["status"] == "ACCEPT"
        assert _files(tmp_path / "hold") == []

        # a cut-off file changes nothing
        text = gzip.decompress(raw).decode().splitlines()
        cut = gzip.compress(("\n".join(text[:-3]) + "\n").encode())
        n = STATE["agent"].store.client.count(names["refs"]).count
        r = loaded.post("/v1/backups/restore-file", files={"file": ("x.gz", cut, "application/gzip")}, headers=ADMIN)
        assert r.status_code == 422 and "incomplete" in r.json()["detail"]
        assert STATE["agent"].store.client.count(names["refs"]).count == n and _files(tmp_path / "hold") == []
        bad = lambda **d: loaded.post("/v1/backups/restore-file", files={"file": ("x.gz", raw, "application/gzip")},  # noqa: E731
                                      data=d, headers=ADMIN).status_code
        assert bad(targets="not json") == 422 and bad(targets='["x"]') == 422 and bad(collections="other") == 422
    finally:
        monkeypatch.delenv("CARDAGENT_BACKUP__TEMP_DIR")
        get_settings.cache_clear()


def test_nothing_kept_on_the_server(loaded, names, monkeypatch):
    from cardagent.settings import get_settings
    monkeypatch.setenv("CARDAGENT_BACKUP__KEEP_ON_SERVER", "false")
    get_settings.cache_clear()
    try:
        assert loaded.get("/v1/backups", headers=ADMIN).json()["keep_on_server"] is False
        r = loaded.post("/v1/backups", json={"collections": [names["fams"]]}, headers=ADMIN)
        assert r.status_code == 409 and "/v1/backups/export" in r.json()["detail"]
        assert loaded.post("/v1/backups/upload", files={"file": ("x.gz", b"x", "application/gzip")},
                           headers=ADMIN).status_code == 409
        raw = loaded.post("/v1/backups/export", json={"collections": [names["fams"]]}, headers=ADMIN).content
        listed = loaded.get("/v1/backups", headers=ADMIN).json()["count"]
        f = {"file": ("x.jsonl.gz", raw, "application/gzip")}
        r = loaded.post("/v1/backups/restore-file", files=f, data={"safety_backup": "true"}, headers=ADMIN)
        assert r.status_code == 422 and "download the current data first" in r.json()["detail"]
        r = loaded.post("/v1/backups/restore-file", files=f, headers=ADMIN)            # default: no safety backup
        assert r.status_code == 200 and r.json()["safety_backup"] is None and r.json()["reloaded"]
        assert loaded.get("/v1/backups", headers=ADMIN).json()["count"] == listed
        assert validate(loaded, good(seed=35)).json()["status"] == "ACCEPT"
    finally:
        monkeypatch.delenv("CARDAGENT_BACKUP__KEEP_ON_SERVER")
        get_settings.cache_clear()
    assert loaded.get("/v1/backups", headers=ADMIN).json()["keep_on_server"] is True


def test_a_cancelled_download_frees_the_lock(loaded, names):
    import gc
    from qdrant_client import models as m
    c = STATE["agent"].store.client
    c.create_collection("big", vectors_config=m.VectorParams(size=64, distance=m.Distance.COSINE))
    rng = __import__("numpy").random.default_rng(0)
    c.upsert("big", [m.PointStruct(id=i, vector=rng.random(64).tolist(), payload={"t": "x" * 2000}) for i in range(3000)])
    try:
        with loaded.stream("POST", "/v1/backups/export", json={"collections": ["big"]}, headers=ADMIN) as r:
            assert r.status_code == 200
            next(r.iter_bytes())                                               # read a little, then hang up
        gc.collect()
        for _ in range(50):
            if not B.BUSY.locked():
                break
            __import__("time").sleep(0.1)
        assert not B.BUSY.locked()
        assert loaded.post("/v1/backups/export", json={"collections": [names["fams"]]}, headers=ADMIN).status_code == 200
    finally:
        c.delete_collection("big")
