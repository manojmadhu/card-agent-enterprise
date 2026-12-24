"""Backup and restore of Qdrant collections (admin: /v1/backups, console: Backup & restore).

A backup is one gzip-compressed JSON-lines file holding one or more collections: their vector
configuration, payload indexes and every point (id, vector, payload). It is read and written with the
normal Qdrant client calls (scroll / create_collection / upsert), so it works against a Qdrant server and
the in-process mode alike, and can be restored into another Qdrant server or version.

    {"type": "backup", "format": "cardagent-qdrant-backup", "version": 1, "id": ..., "created_at": ...,
     "note": ..., "origin": "manual" | "upload" | "safety", "collections": [names]}
    {"type": "collection", "name": ..., "vectors": {...}, "sparse_vectors": {...} | null,
     "on_disk_payload": bool | null, "payload_indexes": {field: type}, "points": n}
    {"type": "point", "c": name, "id": ..., "v": <vector>, "p": {payload}}      (n times)
    {"type": "end", "c": name, "points": n}
    ...                                                                          (next collection)

Dense vectors are stored as base64 float32 ({"f32": "..."}), exact and about 4x smaller than JSON numbers.
Files: <store_dir>/<id>.jsonl.gz plus <id>.json (what the backup holds, for listing). The same file can be
streamed straight to the caller instead (export, origin "export": nothing is kept on the server), and a
file can be restored without being kept (restore_path).

Only collections are backed up. Files outside Qdrant (reference images in qdrant.reference_store_dir, run
photos in runs.store_dir) are not part of a backup.
"""
from __future__ import annotations

import base64
import gzip
import json
import logging
import re
import secrets
import shutil
import threading
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import numpy as np

log = logging.getLogger("cardagent.backup")

FORMAT, VERSION = "cardagent-qdrant-backup", 1
BATCH = 256
ID_RE = re.compile(r"^bk_\d{8}-\d{6}_[0-9a-f]{6}$")
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")

BUSY = threading.Lock()          # one backup or restore at a time per process


class BackupError(ValueError):
    """Bad input or a backup file that cannot be used (the API answers 422)."""


class NotFound(LookupError):
    pass


class NotWritable(OSError):
    """backup.store_dir cannot be written (e.g. a read-only container without a backups volume)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id() -> str:
    return f"bk_{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(3)}"


# ------------------------------------------------------------------ vectors and configuration
def _enc_vec(v):
    if v is None:
        return None
    if isinstance(v, list):
        if v and isinstance(v[0], list):                           # multivector
            return {"multi": [_enc_vec(x) for x in v]}
        return {"f32": base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode()}
    if isinstance(v, dict):                                         # named vectors ({} = no vector)
        return {"named": {k: _enc_vec(x) for k, x in v.items()}}
    if hasattr(v, "indices") and hasattr(v, "values"):              # sparse
        return {"sparse": {"indices": list(v.indices), "values": [float(x) for x in v.values]}}
    raise BackupError(f"unsupported vector type {type(v).__name__}")


def _dec_vec(e, m):
    if e is None:
        return {}
    if "f32" in e:
        return np.frombuffer(base64.b64decode(e["f32"]), dtype="<f4").astype(float).tolist()
    if "named" in e:
        return {k: _dec_vec(x, m) for k, x in e["named"].items()}
    if "multi" in e:
        return [_dec_vec(x, m) for x in e["multi"]]
    if "sparse" in e:
        return m.SparseVector(indices=e["sparse"]["indices"], values=e["sparse"]["values"])
    raise BackupError("unknown vector encoding in backup")


def _dump(x):
    if x is None:
        return None
    if hasattr(x, "model_dump"):
        return x.model_dump(mode="json", exclude_none=True)
    if isinstance(x, dict):
        return {k: _dump(v) for k, v in x.items()}
    return x


def collection_config(client, name: str) -> dict:
    info = client.get_collection(name)
    p = info.config.params
    vec = p.vectors
    vectors = {"named": {k: _dump(v) for k, v in vec.items()}} if isinstance(vec, dict) else {"single": _dump(vec)}
    indexes = {}
    for field, idx in (info.payload_schema or {}).items():
        dt = getattr(idx, "data_type", None)
        indexes[field] = getattr(dt, "value", dt) if dt is not None else "keyword"
    return {"vectors": vectors, "sparse_vectors": _dump(p.sparse_vectors), "on_disk_payload": p.on_disk_payload,
            "payload_indexes": indexes}


def _vectors_config(cfg: dict, m):
    v = cfg["vectors"]
    if "single" in v:
        return m.VectorParams(**v["single"])
    return {k: m.VectorParams(**x) for k, x in v["named"].items()}


def vector_size(cfg: dict) -> int | None:
    single = cfg["vectors"].get("single")
    return single.get("size") if single else None


# ------------------------------------------------------------------ the store
class BackupStore:
    """Backups on disk (store_dir) of collections on the agent's Qdrant client."""

    def __init__(self, client, store_dir: Path, prefix: str):
        from qdrant_client import models as m
        self.client, self.m, self.prefix = client, m, prefix
        self.dir = Path(store_dir)

    def ensure_dir(self) -> Path:
        """The folder for backup files, created when missing; NotWritable when it cannot be written."""
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            probe = self.dir / ".write-test"
            probe.write_bytes(b"")
            probe.unlink()
        except OSError as e:
            raise NotWritable(f"cannot write backups to {self.dir}: {e.strerror or e}. With Docker, mount a volume "
                              "there (docker-compose: backups:/app/data/backups)") from e
        return self.dir

    # ---- the database
    def collections(self) -> list[dict]:
        out = []
        for c in sorted(self.client.get_collections().collections, key=lambda c: c.name):
            try:
                cfg = collection_config(self.client, c.name)
                points = self.client.count(c.name, exact=True).count
            except Exception as e:                                  # noqa: BLE001 - show, don't fail the list
                out.append({"name": c.name, "agent": self._ours(c.name), "error": str(e)})
                continue
            named = cfg["vectors"].get("named")
            kind = ("named" if named else "none") if named is not None else ("dense" if vector_size(cfg) else "none")
            out.append({"name": c.name, "agent": self._ours(c.name), "points": points,
                        "vector_size": vector_size(cfg), "vectors": kind,
                        "payload_indexes": sorted(cfg["payload_indexes"])})
        return out

    def _ours(self, name: str) -> bool:
        return name.startswith(self.prefix + "_")

    def _exists(self, name: str) -> bool:
        return self.client.collection_exists(name)

    # ---- files
    def _paths(self, bid: str) -> tuple[Path, Path]:
        if not ID_RE.match(bid or ""):
            raise NotFound(bid)
        return self.dir / f"{bid}.jsonl.gz", self.dir / f"{bid}.json"

    def list(self) -> list[dict]:
        out = []
        if not self.dir.is_dir():
            return out
        metas = self.dir.glob("bk_*.json")       # newest first (ids only resolve to the second)
        for meta in sorted(metas, key=lambda f: (f.stat().st_mtime_ns, f.name), reverse=True):
            try:
                out.append(json.loads(meta.read_text()))
            except Exception:                                       # noqa: BLE001 - a broken sidecar is skipped
                log.warning("unreadable backup metadata %s", meta)
        return out

    def get(self, bid: str) -> dict:
        data, meta = self._paths(bid)
        if not data.exists() or not meta.exists():
            raise NotFound(bid)
        return json.loads(meta.read_text())

    def file(self, bid: str) -> Path:
        data, _ = self._paths(bid)
        if not data.exists():
            raise NotFound(bid)
        return data

    def delete(self, bid: str) -> None:
        data, meta = self._paths(bid)
        if not data.exists() and not meta.exists():
            raise NotFound(bid)
        data.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)

    # ---- create
    def check_names(self, names: list[str]) -> list[str]:
        names = list(dict.fromkeys(n for n in names if n))
        if not names:
            raise BackupError("collections: choose at least one collection")
        missing = [n for n in names if not self._exists(n)]
        if missing:
            raise NotFound(", ".join(missing))
        return names

    def _lines(self, names: list[str], bid: str, note: str, origin: str, summary: list) -> Iterator[str]:
        """The backup file's lines; appends {name, points, vector_size} to summary per finished collection."""
        yield json.dumps({"type": "backup", "format": FORMAT, "version": VERSION, "id": bid, "created_at": _now(),
                          "note": note, "origin": origin, "collections": names}) + "\n"
        for name in names:
            cfg = collection_config(self.client, name)
            expected = self.client.count(name, exact=True).count
            yield json.dumps({"type": "collection", "name": name, **cfg, "points": expected}) + "\n"
            n = 0
            for p in self._scroll(name):
                yield json.dumps({"type": "point", "c": name, "id": p.id, "v": _enc_vec(p.vector),
                                  "p": p.payload or {}}, ensure_ascii=False) + "\n"
                n += 1
            yield json.dumps({"type": "end", "c": name, "points": n}) + "\n"
            summary.append({"name": name, "points": n, "vector_size": vector_size(cfg)})

    def stream(self, names: list[str], note: str = "") -> Iterator[bytes]:
        """The backup file as gzip chunks, built while it is sent (export: nothing is written to disk). A
        transfer cut off half way gives a file without its last "end" line, which restore refuses."""
        import io
        names = self.check_names(names)
        buf = io.BytesIO()
        gz = gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6)
        for line in self._lines(names, new_id(), note, "export", []):
            gz.write(line.encode("utf-8"))
            if buf.tell() >= 1 << 20:
                yield buf.getvalue()
                buf.seek(0)
                buf.truncate()
        gz.close()
        yield buf.getvalue()

    def create(self, names: list[str], note: str = "", origin: str = "manual") -> dict:
        names = self.check_names(names)
        self.ensure_dir()
        bid, started = new_id(), time.monotonic()
        data, meta = self._paths(bid)
        tmp = data.with_suffix(".part")
        summary = []
        try:
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
                for line in self._lines(names, bid, note, origin, summary):
                    f.write(line)
            tmp.replace(data)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        info = {"id": bid, "created_at": _now(), "note": note, "origin": origin, "collections": summary,
                "points": sum(c["points"] for c in summary), "bytes": data.stat().st_size,
                "filename": data.name, "ms": int((time.monotonic() - started) * 1000)}
        meta.write_text(json.dumps(info, indent=1))
        return info

    def _scroll(self, name: str) -> Iterator:
        offset = None
        while True:
            pts, offset = self.client.scroll(name, limit=BATCH, offset=offset, with_vectors=True, with_payload=True)
            yield from pts
            if offset is None:
                break

    # ---- read a backup file
    @staticmethod
    def read(path: Path) -> Iterator[dict]:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        except (OSError, EOFError, json.JSONDecodeError) as e:
            raise BackupError(f"not a readable backup file: {e}") from e

    def inspect(self, path: Path) -> dict:
        """Check a whole backup file: header, every collection complete. Returns what it holds."""
        it = self.read(path)
        head = next(it, None)
        if not head or head.get("type") != "backup" or head.get("format") != FORMAT:
            raise BackupError("not a card agent Qdrant backup (missing header)")
        if head.get("version") != VERSION:
            raise BackupError(f"backup format version {head.get('version')} is not supported")
        cols, cur, count = [], None, 0
        for rec in it:
            t = rec.get("type")
            if t == "collection":
                if cur:
                    raise BackupError(f"collection {cur['name']} is incomplete")
                if not NAME_RE.match(str(rec.get("name", ""))):
                    raise BackupError("invalid collection name in backup")
                cur, count = rec, 0
            elif t == "point":
                if not cur or rec.get("c") != cur["name"]:
                    raise BackupError("point outside its collection")
                count += 1
            elif t == "end":
                if not cur or rec.get("points") != count:
                    raise BackupError(f"collection {cur and cur['name']} is incomplete")
                cols.append({"name": cur["name"], "points": count, "vector_size": vector_size(cur)})
                cur = None
        if cur:
            raise BackupError(f"collection {cur['name']} is incomplete (file cut off?)")
        if not cols:
            raise BackupError("the backup holds no collection")
        return {"head": head, "collections": cols}

    def add_upload(self, src: Path, note: str = "") -> dict:
        """Register an uploaded backup file (checked in full first). It gets a new id."""
        found = self.inspect(src)
        bid = new_id()
        data, meta = self._paths(bid)
        shutil.move(str(src), data)
        head = found["head"]
        info = {"id": bid, "created_at": _now(), "note": note or head.get("note") or "", "origin": "upload",
                "source_id": head.get("id"), "source_created_at": head.get("created_at"),
                "collections": found["collections"], "points": sum(c["points"] for c in found["collections"]),
                "bytes": data.stat().st_size, "filename": data.name}
        meta.write_text(json.dumps(info, indent=1))
        return info

    # ---- restore
    def plan(self, bid: str, collections: list[str] | None, targets: dict[str, str] | None) -> list[dict]:
        """[{name, target, points, vector_size, exists}] for the chosen collections of a backup."""
        return self.plan_for(self.get(bid)["collections"], collections, targets)

    def plan_for(self, held: list[dict], collections: list[str] | None, targets: dict[str, str] | None) -> list[dict]:
        """The same for a backup file's collections (inspect()["collections"])."""
        have = {c["name"]: c for c in held}
        chosen = list(dict.fromkeys(collections or have))
        unknown = [c for c in chosen if c not in have]
        if unknown:
            raise BackupError(f"not in this backup: {', '.join(unknown)}")
        targets = targets or {}
        bad = [k for k in targets if k not in chosen]
        if bad:
            raise BackupError(f"targets for collections not being restored: {', '.join(bad)}")
        out = []
        for c in chosen:
            tgt = (targets.get(c) or c).strip()
            if not NAME_RE.match(tgt):
                raise BackupError(f"target name {tgt!r}: letters, digits, _ and - only")
            out.append({"name": c, "target": tgt, "points": have[c]["points"], "vector_size": have[c]["vector_size"],
                        "exists": self._exists(tgt)})
        tg = [p["target"] for p in out]
        if len(set(tg)) != len(tg):
            raise BackupError("two collections would be restored into the same target")
        return out

    def restore(self, bid: str, plan: list[dict]) -> list[dict]:
        """Replace each target collection with the backup's copy: delete it, create it with the backed-up
        configuration and payload indexes, upsert every point, check the count."""
        return self.restore_path(self.file(bid), plan)

    def restore_path(self, path: Path, plan: list[dict]) -> list[dict]:
        """restore() from any backup file (inspected first), e.g. an upload that is not kept."""
        by_name = {p["name"]: p for p in plan}
        done, cur, batch = [], None, []

        def flush():
            if batch:
                self.client.upsert(cur["target"], batch, wait=True)
                batch.clear()

        for rec in self.read(path):
            t = rec.get("type")
            if t == "collection":
                cur = by_name.get(rec["name"])
                if cur:
                    self._recreate(cur["target"], rec)
                    cur["_n"] = 0
            elif t == "point" and cur and rec["c"] == cur["name"]:
                batch.append(self.m.PointStruct(id=rec["id"], vector=_dec_vec(rec.get("v"), self.m), payload=rec.get("p") or {}))
                cur["_n"] += 1
                if len(batch) >= BATCH:
                    flush()
            elif t == "end" and cur and rec["c"] == cur["name"]:
                flush()
                got = self.client.count(cur["target"], exact=True).count
                if got != rec["points"]:
                    raise BackupError(f"{cur['target']}: {got} points after restore, backup has {rec['points']}")
                done.append({"name": cur["name"], "target": cur["target"], "points": got})
                cur = None
        return done

    def _recreate(self, target: str, rec: dict) -> None:
        m, c = self.m, self.client
        if c.collection_exists(target):
            c.delete_collection(target)
        kw = {"vectors_config": _vectors_config(rec, m)}
        if rec.get("sparse_vectors"):
            kw["sparse_vectors_config"] = {k: m.SparseVectorParams(**v) for k, v in rec["sparse_vectors"].items()}
        if rec.get("on_disk_payload") is not None:
            kw["on_disk_payload"] = rec["on_disk_payload"]
        c.create_collection(target, **kw)
        with warnings.catch_warnings():                             # local/embedded mode ignores payload indexes
            warnings.simplefilter("ignore")
            for field, dtype in (rec.get("payload_indexes") or {}).items():
                try:
                    c.create_payload_index(target, field, m.PayloadSchemaType(dtype))
                except Exception as e:                              # noqa: BLE001 - an index is an optimisation
                    log.warning("payload index %s.%s (%s) not created: %s", target, field, dtype, e)
