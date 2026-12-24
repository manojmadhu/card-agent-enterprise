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
POST   /v1/backups/export            {"collections": [...], "note"?} -> the backup file, streamed while it is
                                      built; nothing is kept on the server
POST   /v1/backups/restore-file      multipart file + collections?, targets? (JSON), safety_backup?, force? ->
                                      restore straight from a file; the file is not kept

backup.keep_on_server=false: nothing is ever kept on the server (create, upload and server-side safety
backups answer 409 / 422); export and restore-file still work.

Restore replaces the target collections. By default the current content of every target that exists is
backed up first ("safety" backup, listed like any other). Restoring the agent's own collections reloads
the agent and bumps the registry revision, so every replica picks the restored data up.
"""
from __future__ import annotations

import json
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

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


def _keep() -> bool:
    return get_settings().backup.keep_on_server


def _need_keep():
    if not _keep():
        raise HTTPException(409, "backups are not kept on this server (backup.keep_on_server: false): download "
                                 "one with POST /v1/backups/export, restore one with POST /v1/backups/restore-file")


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
            "writable": writable, "problem": problem, "keep_on_server": _keep()}


@router.post("", status_code=201)
async def create(body: CreateBody, a: CardAgent = Depends(agent)):
    """Back up the chosen collections into one file."""
    _need_keep()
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
    _need_keep()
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
    _check_plan(a, plan, body.force, body.safety_backup)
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
    reloaded = await _after_restore(a, done)
    audit("backup_restore", id=bid, collections=[d["target"] for d in done], safety=safety and safety["id"])
    return {"restored": done, "safety_backup": safety, "reloaded": reloaded}


def _check_plan(a: CardAgent, plan: list[dict], force: bool, safety_backup: bool) -> None:
    refs = a.store.refs_col
    for p in plan:
        if p["target"] == refs and p["vector_size"] != a.embedder.dim and not force:
            raise HTTPException(409, f"{refs}: the backup's vectors have size {p['vector_size']}, the service's "
                                     f"embedder {a.embedder.dim}; the agent could not search them. "
                                     "Send force=true to restore anyway.")
    if safety_backup and not _keep() and any(p["exists"] for p in plan):
        raise HTTPException(422, "safety_backup: backups are not kept on this server (backup.keep_on_server: "
                                 "false); download the current data first (POST /v1/backups/export) and send "
                                 "safety_backup=false")


async def _after_restore(a: CardAgent, done: list[dict]):
    """Reload when one of the agent's own collections was restored; the registry version, or an error."""
    if not any(d["target"].startswith(a.store.cfg.collection_prefix + "_") for d in done):
        return None
    try:
        await run_in_threadpool(a.store.bump_revision)                # every replica reloads
        return (await run_in_threadpool(a.reload)).get("version")
    except Exception as e:                                           # noqa: BLE001 - data is restored; say so
        return f"reload failed: {e}"


@router.post("/export")
async def export(body: CreateBody, a: CardAgent = Depends(agent)):
    """The backup file of the chosen collections, streamed to the caller while it is built. Nothing is
    written on the server and it is not listed. Restore it with /restore-file (or /upload + /restore)."""
    st = store(a)
    try:
        names = st.check_names(body.collections)
    except NotFound as e:
        raise HTTPException(404, f"collection not found: {e}")
    except BackupError as e:
        raise HTTPException(422, str(e))
    _busy()
    freed = threading.Event()

    def release():                      # once: when the stream ends, fails, or the client hung up early
        if not freed.is_set():
            freed.set()
            BUSY.release()

    def chunks():
        try:
            yield from st.stream(names, body.note.strip())
        finally:
            release()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    audit("backup_export", collections=names)
    # the background task runs after the response, also when the client left before the first byte (then
    # the generator never started and its finally does not run)
    return StreamingResponse(chunks(), media_type="application/gzip", background=BackgroundTask(release),
                             headers={"Content-Disposition": f'attachment; filename="qdrant-export-{stamp}.jsonl.gz"'})


@router.post("/restore-file")
async def restore_file(file: UploadFile = File(...), collections: str = Form(""), targets: str = Form(""),
                       safety_backup: bool | None = Form(None), force: bool = Form(False),
                       a: CardAgent = Depends(agent)):
    """Restore straight from a backup file; the file is checked in full first and not kept. collections:
    comma-separated (default all), targets: JSON {name: new_name}. safety_backup (default: on when backups
    are kept on the server) backs up the targets that exist on the server first."""
    s, st = get_settings(), store(a)
    keep_safety = _keep() if safety_backup is None else safety_backup
    try:
        tmap = json.loads(targets) if targets.strip() else None
    except json.JSONDecodeError:
        raise HTTPException(422, 'targets: a JSON object, e.g. {"cardagent_refs": "refs_copy"}')
    if tmap is not None and (not isinstance(tmap, dict) or not all(isinstance(v, str) for v in tmap.values())):
        raise HTTPException(422, 'targets: a JSON object, e.g. {"cardagent_refs": "refs_copy"}')
    chosen = [c.strip() for c in collections.split(",") if c.strip()] or None
    tmp_dir = Path(s.backup.temp_dir) if s.backup.temp_dir else Path(tempfile.gettempdir())
    if not tmp_dir.is_absolute():
        tmp_dir = s.path(s.backup.temp_dir)
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(dir=tmp_dir, prefix="restore_", suffix=".part", delete=False)
    except OSError as e:
        raise HTTPException(507, f"cannot hold the file in {tmp_dir} (backup.temp_dir): {e.strerror or e}")
    path = Path(tmp.name)
    try:
        size, limit = 0, s.backup.max_upload_bytes
        with tmp:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"backup file larger than {limit} bytes (backup.max_upload_bytes)")
                tmp.write(chunk)
        try:
            found = await run_in_threadpool(st.inspect, path)
            plan = st.plan_for(found["collections"], chosen, tmap)
        except BackupError as e:
            raise HTTPException(422, str(e))
        _check_plan(a, plan, force, keep_safety)
        _busy()
        safety = None
        try:
            existing = [p["target"] for p in plan if p["exists"]]
            if keep_safety and existing:
                try:
                    safety = await run_in_threadpool(st.create, existing, f"before restoring {file.filename or 'a file'}", "safety")
                except NotWritable as e:
                    raise HTTPException(507, f"{e}; nothing was restored")
            try:
                done = await run_in_threadpool(st.restore_path, path, plan)
            except Exception as e:                                   # noqa: BLE001 - say where the old data is
                raise HTTPException(500, f"restore failed: {e}" + (f"; the previous data is in backup {safety['id']}" if safety else ""))
        finally:
            BUSY.release()
    finally:
        path.unlink(missing_ok=True)
    reloaded = await _after_restore(a, done)
    head = found["head"]
    audit("backup_restore_file", source_id=head.get("id"), collections=[d["target"] for d in done],
          safety=safety and safety["id"])
    return {"restored": done, "safety_backup": safety, "reloaded": reloaded,
            "file": {"source_id": head.get("id"), "created_at": head.get("created_at"), "origin": head.get("origin"),
                     "collections": found["collections"]}}
