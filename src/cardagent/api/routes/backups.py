"""Backup and restore of the Qdrant collections (admin). Backups are files on the API server
(backup.store_dir); download one to keep it elsewhere, upload one to restore it (also on another server).

GET    /v1/backups/qdrant            the connection and its collections (name, points, vectors)
GET    /v1/backups                   stored backups, newest first
POST   /v1/backups                   {"collections": [...], "note": "..."} -> a new backup
POST   /v1/backups/upload            multipart file (+ note) -> the backup, checked in full
GET    /v1/backups/{id}              one backup
GET    /v1/backups/{id}/download     the backup file (.jsonl.gz)
DELETE /v1/backups/{id}
POST   /v1/backups/{id}/restore      {"collections"?, "targets"?: {name: new_name}, "safety_backup": true,
                                      "force": false} -> replaces each target collection

Restore replaces the target collections. By default the current content of every target that exists is
backed up first ("safety" backup, listed like any other). Restoring the agent's own collections reloads
the agent and bumps the registry revision, so every replica picks the restored data up.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ...agent import CardAgent
from ...settings import get_settings
from ...store.backup import BUSY, BackupError, BackupStore, NotFound, NotWritable
from ..deps import agent, audit, require_admin

router = APIRouter(prefix="/v1/backups", tags=["backups"], dependencies=[Depends(require_admin)])


class CreateBody(BaseModel):
    collections: list[str] = Field(min_length=1, max_length=50)
    note: str = Field("", max_length=500)


class RestoreBody(BaseModel):
    collections: list[str] | None = None         # default: every collection in the backup
    targets: dict[str, str] | None = None        # restore a collection under another name
    safety_backup: bool = True                   # back up the targets that exist before replacing them
    force: bool = False                          # restore the reference vectors even if their size differs


def store(a: CardAgent) -> BackupStore:
    s = get_settings()
    return BackupStore(a.store.client, s.path(s.backup.store_dir), a.store.cfg.collection_prefix)


def _busy():
    if not BUSY.acquire(blocking=False):
        raise HTTPException(409, "another backup or restore is running; try again when it has finished")


def _where(a: CardAgent) -> dict:
    cfg = a.store.cfg
    if cfg.location:
        return {"mode": "in-process", "url": cfg.location}
    if cfg.path:
        return {"mode": "embedded", "url": cfg.path}
    u = urlsplit(cfg.url)
    return {"mode": "server", "url": f"{u.scheme}://{u.hostname}{':' + str(u.port) if u.port else ''}",
            "api_key_set": bool(cfg.api_key)}


@router.get("/qdrant")
async def qdrant(a: CardAgent = Depends(agent)):
    """The agent's Qdrant connection (the key is never shown) and every collection on it."""
    out = {**_where(a), "prefix": a.store.cfg.collection_prefix}
    try:
        out["collections"] = await run_in_threadpool(lambda: store(a).collections())
        out["connected"] = True
    except Exception as e:                                          # noqa: BLE001 - report, don't fail
        out.update(connected=False, error=str(e), collections=[])
    return out


@router.get("")
def list_backups(a: CardAgent = Depends(agent)):
    st = store(a)
    items = st.list()
    try:
        st.ensure_dir()
        writable, problem = True, None
    except NotWritable as e:
        writable, problem = False, str(e)
    return {"items": items, "count": len(items), "store_dir": str(get_settings().backup.store_dir),
            "writable": writable, "problem": problem}


@router.post("", status_code=201)
async def create(body: CreateBody, a: CardAgent = Depends(agent)):
    """Back up the chosen collections into one file."""
    _busy()
    try:
        info = await run_in_threadpool(store(a).create, body.collections, body.note.strip())
    except NotFound as e:
        raise HTTPException(404, f"collection not found: {e}")
    except NotWritable as e:
        raise HTTPException(507, str(e))
    except BackupError as e:
        raise HTTPException(422, str(e))
    finally:
        BUSY.release()
    audit("backup_create", id=info["id"], collections=[c["name"] for c in info["collections"]], points=info["points"])
    return info


@router.post("/upload", status_code=201)
async def upload(file: UploadFile = File(...), note: str = Form(""), a: CardAgent = Depends(agent)):
    """Add a backup file (downloaded earlier, or from another server). It is checked in full."""
    s, st = get_settings(), store(a)
    limit = s.backup.max_upload_bytes
    try:
        st.ensure_dir()
    except NotWritable as e:
        raise HTTPException(507, str(e))
    with tempfile.NamedTemporaryFile(dir=st.dir, prefix="upload_", suffix=".part", delete=False) as tmp:
        size = 0
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                raise HTTPException(413, f"backup file larger than {limit} bytes (backup.max_upload_bytes)")
            tmp.write(chunk)
    try:
        info = await run_in_threadpool(st.add_upload, Path(tmp.name), note.strip()[:500])
    except BackupError as e:
        raise HTTPException(422, str(e))
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    audit("backup_upload", id=info["id"], points=info["points"])
    return info


@router.get("/{bid}")
def get_backup(bid: str, a: CardAgent = Depends(agent)):
    try:
        return store(a).get(bid)
    except NotFound:
        raise HTTPException(404, "backup not found")


@router.get("/{bid}/download")
def download(bid: str, a: CardAgent = Depends(agent)):
    try:
        path = store(a).file(bid)
    except NotFound:
        raise HTTPException(404, "backup not found")
    audit("backup_download", id=bid)
    return FileResponse(path, media_type="application/gzip", filename=f"qdrant-{bid}.jsonl.gz")


@router.delete("/{bid}")
def delete(bid: str, a: CardAgent = Depends(agent)):
    try:
        store(a).delete(bid)
    except NotFound:
        raise HTTPException(404, "backup not found")
    audit("backup_delete", id=bid)
    return {"deleted": bid}


@router.post("/{bid}/restore")
async def restore(bid: str, body: RestoreBody, a: CardAgent = Depends(agent)):
    """Replace the target collections with the backup's copies (see the module description)."""
    st = store(a)
    try:
        plan = st.plan(bid, body.collections, body.targets)
    except NotFound:
        raise HTTPException(404, "backup not found")
    except BackupError as e:
        raise HTTPException(422, str(e))
    refs = a.store.refs_col
    for p in plan:
        if p["target"] == refs and p["vector_size"] != a.embedder.dim and not body.force:
            raise HTTPException(409, f"{refs}: the backup's vectors have size {p['vector_size']}, the service's "
                                     f"embedder {a.embedder.dim}; the agent could not search them. "
                                     "Send force=true to restore anyway.")
    _busy()
    safety = None
    try:
        existing = [p["target"] for p in plan if p["exists"]]
        if body.safety_backup and existing:
            try:
                safety = await run_in_threadpool(st.create, existing, f"before restoring {bid}", "safety")
            except NotWritable as e:
                raise HTTPException(507, f"{e}; nothing was restored")
        try:
            done = await run_in_threadpool(st.restore, bid, plan)
        except Exception as e:                                       # noqa: BLE001 - say where the old data is
            raise HTTPException(500, f"restore failed: {e}" + (f"; the previous data is in backup {safety['id']}" if safety else ""))
    finally:
        BUSY.release()
    reloaded = None
    if any(d["target"].startswith(a.store.cfg.collection_prefix + "_") for d in done):   # the agent's own data
        try:
            await run_in_threadpool(a.store.bump_revision)       # every replica reloads
            reloaded = (await run_in_threadpool(a.reload)).get("version")
        except Exception as e:                                       # noqa: BLE001 - data is restored; say so
            reloaded = f"reload failed: {e}"
    audit("backup_restore", id=bid, collections=[d["target"] for d in done], safety=safety and safety["id"])
    return {"restored": done, "safety_backup": safety, "reloaded": reloaded}
