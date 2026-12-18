#!/usr/bin/env python3
"""m13_vault_watch.py - import human vault edits back into the memory store.

DB canonical; the vault is a view that may propose. everos-port Phase 4.2.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import memory_proposals as MP
from serve.memory import MemoryService, store_dbname

VAULT_CLASSES = ("USR", "MEM", "TECH", "DEC", "OPS", "HW", "POL", "BIO", "AI",
                 "STR", "EVAL", "REL", "HUM", "SOC", "FIC", "DOC", "WILD")
READONLY_KINDS = ("case", "skill", "page")
# Exporter-generated files m10 now lists in the manifest (Home.md + the two .base
# ledgers): owned, but never importable content - a watcher must not error on them.
GENERATED_FILES = ("Home.md", "facts.base", "chain.base")
SECTIONS_CUT = ("Connections", "Concepts", "Code", "Related by meaning", "Earlier states")

MANIFEST_NAME = ".strata-vault.json"


def _scalar(key, val):
    if val == "true":
        return True
    if val == "false":
        return False
    if len(val) >= 2 and val.startswith('"') and val.endswith('"'):
        return val[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    if key in ("id", "proof", "updated", "rev"):
        try:
            return int(val)
        except ValueError:
            return val
    if key == "confidence":
        try:
            return int(val)
        except ValueError:
            try:
                return float(val)
            except ValueError:
                return val
    return val


def parse_frontmatter(text) -> tuple[dict, str]:
    """Split m10's emitted frontmatter subset from the body."""
    text = str(text or "")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end = i
            break
    if end is None:
        return {}, text
    meta = {}
    last_key = None
    i = 1
    while i < end:
        ln = lines[i]
        stripped = ln.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("- "):
            item = stripped[2:].strip()
            if len(item) >= 2 and item.startswith('"') and item.endswith('"'):
                item = item[1:-1].replace('\\"', '"').replace("\\\\", "\\")
            if last_key is not None:
                if not isinstance(meta.get(last_key), list):
                    meta[last_key] = []
                meta[last_key].append(item)
            i += 1
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*):\s*(.*)$", ln)
        if not m:
            i += 1
            continue
        key, val = m.group(1), m.group(2).strip()
        last_key = key
        meta[key] = [] if val == "" else _scalar(key, val)
        i += 1
    return meta, "\n".join(lines[end + 1:])


def body_text(body: str) -> str:
    """Row text only: cut at the first cut-section heading, strip trailing whitespace."""
    out = []
    for ln in str(body or "").splitlines():
        s = ln.strip()
        if s.startswith("## ") and s[3:].strip() in SECTIONS_CUT:
            break
        out.append(ln)
    return "\n".join(out).rstrip()


def _norm_lines(s) -> str:
    return "\n".join(ln.rstrip() for ln in str(s or "").strip().splitlines())


def load_manifest(out: Path) -> dict:
    p = Path(out) / MANIFEST_NAME
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _row(svc, rid):
    with svc.lock:
        try:
            cur = svc.conn.cursor()
            cur.execute(
                "SELECT id,scope,text,source,confidence,class,invalid_at,superseded_by,"
                "extract(epoch from updated_at) FROM memories WHERE id=%s",
                (rid,),
            )
            r = cur.fetchone()
            svc.conn.commit()
        except Exception:
            svc.conn.rollback()
            raise
    if r is None:
        return None
    return {
        "id": r[0],
        "scope": r[1],
        "text": r[2],
        "source": r[3],
        "confidence": r[4],
        "class": r[5],
        "invalid_at": r[6],
        "superseded_by": r[7],
        "updated_epoch": float(r[8]) if r[8] is not None else 0.0,
    }


def _propose(svc, payload, evidence, scope="user", confidence=0.6) -> dict:
    # Under svc.lock, like every other store touch in this file: MP.propose writes and
    # commits on the shared connection, and the server's own callers hold the lock.
    with svc.lock:
        return MP.propose(svc.conn, "fact", scope, payload, evidence,
                          confidence=confidence, note="vault watcher")


def _leading_id(name: str):
    m = re.match(r"^(\d+)", name)
    return int(m.group(1)) if m else None


def _handle_owned(out, rel, p, svc, apply, res):
    if rel in GENERATED_FILES or rel.endswith(".base"):
        res["read_only"] += 1
        return
    if p is None:
        # DELETED path: manifest owns it, disk no longer has it.
        rid = _leading_id(Path(rel).name)
        if rid is None:
            # review fix (live vault has thousands): generated index notes (concepts,
            # code tier, profile) carry no row id and are read-only by construction.
            if rel == "profile.md" or rel.startswith(("_CONCEPT", "code/")):
                res["read_only"] += 1
            else:
                res["errors"].append(f"{rel}: no id")
            return
        row = _row(svc, rid)
        if row is None or row["invalid_at"] is not None:
            res["skipped_tombstone"] += 1
            return
        head = (row["class"] or "").split("/")[0].upper()
        if head in ("CASE", "SKILL"):
            res["read_only"] += 1
            return
        if apply:
            _propose(svc,
                     {"text": row["text"], "action": "deprecate", "memory_id": rid,
                      "class": row["class"], "source": "vault",
                      "provenance": {"vault_file": rel, "reason": "vault note deleted"}},
                     {"memory_ids": [rid], "vault_file": rel})
        res["proposed_deletes"] += 1
        return

    text = p.read_text()
    meta, body = parse_frontmatter(text)
    # review fix: read-only kinds (incl. the profile page, which has no row id) are
    # counted BEFORE the id requirement, or profile.md errors on every run.
    if meta.get("kind") in READONLY_KINDS or meta.get("name") == "profile" \
            or meta.get("concept") is not None or rel.startswith(("_CONCEPT", "code/")):
        res["read_only"] += 1
        return
    rid = meta.get("id")
    if rid is None:
        rid = _leading_id(p.name)
    if rid is None:
        res["errors"].append(f"{rel}: no id")
        return
    row = _row(svc, rid)
    if row is None:
        # a purged row's stale note: expected on a vault exported before a purge, not a
        # watcher failure - counted with the tombstones and left exactly as found.
        res["skipped_tombstone"] += 1
        return
    head = (row["class"] or meta.get("shelf") or "").split("/")[0].upper()
    kind = meta.get("kind") or {"CASE": "case", "SKILL": "skill", "PAGE": "page"}.get(head, "")
    if kind in READONLY_KINDS or head in ("CASE", "SKILL") or meta.get("name") == "profile":
        res["read_only"] += 1
        return
    note = body_text(body)
    if row["invalid_at"] is not None:
        res["skipped_tombstone"] += 1
        return
    status = meta.get("status")
    if status in ("deprecated", "rejected"):
        # vault-originated deprecation: proposal only, human promotes.
        if apply:
            _propose(svc,
                     {"text": row["text"], "action": "deprecate", "memory_id": rid,
                      "class": row["class"] or meta.get("shelf"), "source": "vault",
                      "provenance": {"vault_file": rel,
                                     "reason": meta.get("deprecation_reason") or f"vault status={status}"}},
                     {"memory_ids": [rid], "vault_file": rel})
        res["proposed_deletes"] += 1
        return
    if _norm_lines(note) == _norm_lines(row["text"]):
        res["unchanged"] += 1
        return
    mtime = p.stat().st_mtime
    if row["updated_epoch"] and row["updated_epoch"] > mtime + 1:
        # DB newer than the file and bodies differ: DB wins.
        res["conflicted"] += 1
        if apply:
            cp = p.with_suffix(".conflict.md") if p.suffix == ".md" else Path(str(p) + ".conflict.md")
            if not cp.exists() or cp.read_text() != text:
                cp.write_text(text)
        return
    if not apply:
        res["corrected"] += 1
        return
    if head and head not in VAULT_CLASSES:
        res["errors"].append(f"{rel}: class {head} not importable")
        return
    if svc.is_do_not_record(note):
        res["errors"].append(f"{rel}: edited text is do-not-record")
        return
    svc.correct(note, rid, scope=row["scope"], source="vault",
                provenance={"vault_file": rel, "content_sha256": meta.get("content_sha256")},
                klass=row["class"] or None)
    res["corrected"] += 1


def _handle_inbox(out, rel, p, svc, apply, res):
    text = p.read_text()
    meta, body = parse_frontmatter(text)
    shelf = meta.get("shelf") or ""
    head = str(shelf).split("/")[0].upper()
    if not head or head not in VAULT_CLASSES or head in ("CASE", "SKILL", "PAGE", "DOC"):
        res["errors"].append(f"{rel}: class {head or '?'} not importable")
        return
    note = body_text(body)
    if not note:
        res["errors"].append(f"{rel}: empty body")
        return
    if svc.is_do_not_record(note):
        res["errors"].append(f"{rel}: edited text is do-not-record")
        return
    if apply:
        svc.remember(note, scope=meta.get("scope") or "default", source="vault",
                     provenance={"vault_file": rel}, klass=shelf or None, guard=False)
        # CONSUME the inbox file (item 36): an imported drop must not re-import on
        # every run forever. Only on apply, only after remember() succeeded - a
        # dry run (or a failed import, which raised above) leaves the file in place.
        p.unlink()
    res["imported"] += 1


def watch(out, svc, *, apply=True) -> dict:
    out = Path(out)
    res = {"imported": 0, "corrected": 0, "conflicted": 0, "proposed_deletes": 0,
           "unchanged": 0, "read_only": 0, "skipped_human": 0, "skipped_tombstone": 0,
           "errors": []}
    manifest = load_manifest(out)
    owned = set(manifest.get("files") or [])
    disk = {}
    for p in out.rglob("*.md"):
        disk[p.relative_to(out).as_posix()] = p
    for rel in sorted(set(disk) | owned):
        p = disk.get(rel)
        try:
            if rel in owned:
                _handle_owned(out, rel, p, svc, apply, res)
            elif rel.startswith("inbox/"):
                _handle_inbox(out, rel, p, svc, apply, res)
            else:
                res["skipped_human"] += 1
        except Exception as e:
            res["errors"].append(f"{rel}: {type(e).__name__}:{e}"[:200])
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Import human vault edits back into the memory store.")
    ap.add_argument("--out", required=True, help="vault directory")
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE") or "/tank/store/memory-eval")
    ap.add_argument("--apply", action="store_true", help="write changes (default: dry-run counts)")
    ap.add_argument("--once", action="store_true", help="accepted no-op for timer compatibility")
    a = ap.parse_args(argv)
    uri = f"postgresql://postgres@/{store_dbname(a.dir)}?host={os.path.join(a.dir, 'pgdata')}&port=5432"
    # honour memory.vault_watch from the newest run config (the lane's off-gate, item 48a)
    _vw = True
    try:
        import glob as _glob
        for _p in sorted(_glob.glob(os.path.expanduser("~/.local/share/strata/*.json")) +
                         _glob.glob("terminal/strata-*.json"), key=lambda x: os.path.getmtime(x), reverse=True):
            try:
                _cfg = json.loads(Path(_p).read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            _m = _cfg.get("memory") if isinstance(_cfg, dict) else None
            if isinstance(_m, dict) and "vault_watch" in _m:
                _vw = bool(_m["vault_watch"])
                break
    except Exception:
        pass
    if not _vw:
        print(json.dumps({"skipped": "memory.vault_watch is false in the run config"}))
        return 0
    svc = MemoryService(a.dir, pg_uri=uri)
    try:
        result = watch(Path(a.out), svc, apply=a.apply)
    finally:
        svc.close()
    print(json.dumps(result, indent=1))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())