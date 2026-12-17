#!/usr/bin/env python3
"""m12_reflect - weekly offline reflection (everos-port Phase 2.1).

Reads active USR/DEC facts + procedural cases/skills from the store, asks the
local model ONCE for a grounded reflection, validates hard, and files PROPOSALS
ONLY (never active rows). Dry-run by default; --apply files.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

# m17-style sys.path setup: tools dir for sibling tools, ROOT for serve.*.
TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent   # review fix: terminal/ (the delegate had one parent too many)
for _p in (str(TOOLS_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m17_distill_skills import ask, wait_for_idle, parse_skill_json  # noqa: E402
import serve.memory_procedural as P  # noqa: E402
import serve.memory_gate as G  # noqa: E402
from serve.memory import attach  # noqa: E402

SECTIONS = {"Who", "Standing preferences", "Projects"}
KINDS = {"explicit_info", "implicit_traits"}


def load_inputs(conn, facts_limit=200, cases_limit=100) -> dict:
    """Pull reflection inputs straight from the store.

    Sensitive rows are filtered HERE, before any prompt exists: the reflection
    model must never see politics/religion/health/finance/family material, so
    G.sensitive_kind gates facts and procedural text alike.
    """
    cur = conn.cursor()
    cur.execute(
        "SELECT id, scope, class, text, source, confidence, hits "
        # review fix: memories has no status column - active means invalid_at IS NULL (the
        # store law); the delegate's status='active' would have errored on first contact.
        "FROM memories WHERE invalid_at IS NULL AND (class LIKE 'USR%%' OR class LIKE 'DEC%%') "
        "ORDER BY confidence DESC, hits DESC, id DESC LIMIT %s",
        (facts_limit,),
    )
    facts = []
    for fid, scope, klass, text, source, conf, hits in cur.fetchall():
        if G.sensitive_kind(text, klass):
            continue
        facts.append({"id": fid, "scope": scope, "class": klass,
                      "text": P.sanitize_case_text(text), "source": source,
                      "confidence": conf, "hits": hits})
    out = {"facts": facts, "cases": [], "skills": []}
    for kind, key in (("case", "cases"), ("skill", "skills")):
        cur.execute(
            "SELECT p.memory_id, m.scope, m.class, m.text, m.source, "
            "p.task_intent, p.approach, p.outcome, p.key_insight, p.quality, "
            "p.verified, p.source_ids, p.cluster_key "
            "FROM procedural p JOIN memories m ON m.id = p.memory_id "
            "WHERE m.invalid_at IS NULL AND p.kind=%s ORDER BY m.updated_at DESC LIMIT %s",
            (kind, cases_limit),
        )
        rows = []
        for (memory_id, scope, klass, text, source, task_intent, approach,
             outcome, key_insight, quality, verified, source_ids, cluster_key) in cur.fetchall():
            # Item 32: the docstring's law applied to facts only - sensitive CASE/SKILL
            # text reached the reflection prompt unfiltered. Gate on every text field
            # that will enter the prompt (class shelf first, then keywords).
            _gate_text = "\n".join(str(x or "") for x in
                                   (text, task_intent, approach, outcome, key_insight))
            if G.sensitive_kind(_gate_text, klass):
                continue
            rows.append({
                "memory_id": memory_id, "scope": scope, "class": klass,
                "text": P.sanitize_case_text(text), "source": source,
                "task_intent": P.sanitize_case_text(task_intent or ""),
                "approach": P.sanitize_case_text(approach or ""),
                "outcome": P.sanitize_case_text(outcome or ""),
                "key_insight": P.sanitize_case_text(key_insight or ""),
                "quality": quality, "verified": verified,
                "source_ids": list(source_ids or []), "cluster_key": cluster_key,
            })
        out[key] = rows
    cur.close()
    return out


def build_prompt(inputs) -> str:
    """One-shot grounded reflection prompt: strict header + strict JSON schema."""
    lines = [
        "You are the weekly memory reflection pass.",
        "Record ONLY what the inputs state. NEVER infer names, times, versions, results, traits, or preferences no input states.",
        "Sensitive subjects (politics, religion, health, finance, family) must NEVER appear.",
        "",
        "Respond with STRICT JSON only, exactly this shape:",
        '{"profile_items":[{"section":"Who|Standing preferences|Projects","kind":"explicit_info|implicit_traits","text":"...","evidence_ids":[1]}],',
        ' "do_not_record":[{"text":"topic phrase","evidence_ids":[1]}],',
        ' "pending":[{"text":"...","evidence_ids":[1]}],',
        ' "skill_updates":[{"name":"","description":"","trigger":"","steps":["..."],"key_insight":"","confidence":0.5,"source_ids":[3]}]}',
        "",
        "Rules:",
        "- Every evidence_ids entry must be an id PRINTED in the inputs below.",
        "- explicit_info only for directly stated facts; implicit_traits go in pending unless 2+ evidence ids.",
        "- skill_updates only refine a skill whose source cases are all in the CASES input.",
        "- do_not_record ONLY for facts where the user explicitly said do not record / forget / "
        "keep it out of memory; sensitive content alone NEVER qualifies (that is not a request).",
        "- pending is for traits/preferences only - never plans, tasks, projects, or one-off events.",
        "- BE SPARSE: at most 10 profile_items, at most 10 pending, at most 5 do_not_record. "
        "Only stable, repeated, or directly user-stated material belongs in the profile; most "
        "facts do NOT. When in doubt, omit - the sweep already keeps the fact itself.",
        "",
        "FACTS (id,class,scope,source,text):",
    ]
    for f in inputs["facts"]:
        lines.append(f"{f['id']}|{f['class']}|{f['scope']}|{f['source']}|{f['text']}")
    lines += ["", "CASES (id = memory_id, scope, class, source, task_intent, approach, outcome, key_insight):"]
    for c in inputs["cases"]:
        lines.append(f"{c['memory_id']}|{c['scope']}|{c['class']}|{c['source']}|"
                     f"{c['task_intent']}|{c['approach']}|{c['outcome']}|{c['key_insight']}")
    lines += ["", "SKILLS (id = memory_id, scope, class, source, text, key_insight):"]
    for s in inputs["skills"]:
        lines.append(f"{s['memory_id']}|{s['scope']}|{s['class']}|{s['source']}|{s['text']}|{s['key_insight']}")
    return "\n".join(lines)


def _strip_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _loads_json(text: str) -> dict:
    """Fence-strip + json.loads, substring fallback like m17."""
    t = _strip_fence(text)
    try:
        return json.loads(t)
    except Exception:
        pass
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end > start:
        return json.loads(t[start:end + 1])
    raise ValueError("no JSON object in model output")


def _clean_text(raw) -> str:
    return " ".join(P.sanitize_case_text(str(raw or "")).split())


def _clean_evidence(raw, fact_ids):
    """Evidence law (review fix, 2026-12-16): an item citing ids that were never input (or
    citing nothing) is DROPPED by the caller, not fatal to the whole reflection - one
    hallucinated id in a weekly pass must not zero the week's filings. Returns the sorted
    id list, or None when the item's evidence does not hold."""
    if not isinstance(raw, (list, tuple)):
        return None
    try:
        ids = sorted({int(i) for i in raw})
    except (TypeError, ValueError):
        return None
    if not ids or any(i not in fact_ids for i in ids):
        return None
    return ids


_DNR_RE = re.compile(r"\b(do not record|don't record|never (record|store|remember)|forget (this|it|that)|"
                     r"keep (this|it|that) out of memory|not (recorded|stored) in memory)\b", re.I)


def parse_reflection(text, fact_ids, case_ids, skill_source_ids=None, evidence_texts=None) -> dict:
    """Validate the model's reflection.

    Sensitive items drop silently (counted in dropped_sensitive); structural
    junk raises ValueError so the whole reflection is refused and nothing is
    filed. skill_updates reuse m17's parse_skill_json verbatim.
    """
    fact_ids, case_ids = set(fact_ids), set(case_ids)
    doc = _loads_json(text)
    if not isinstance(doc, dict):
        raise ValueError("reflection JSON must be an object")
    profile, pending, dnr, skills = [], [], [], []
    dropped = 0
    dropped_evidence = 0

    def clean_item(raw, default_section):
        """One cleaned item, or None when its evidence does not hold (dropped upstream)."""
        if not isinstance(raw, dict):
            raise ValueError("item must be an object")
        item_text = _clean_text(raw.get("text"))
        if not item_text:
            raise ValueError("item text empty")
        ev = _clean_evidence(raw.get("evidence_ids"), fact_ids)
        if ev is None:
            return None
        return {"text": item_text, "evidence_ids": ev,
                "section": raw.get("section") or default_section}

    for raw in doc.get("profile_items") or []:
        if not isinstance(raw, dict):
            raise ValueError("profile item must be an object")
        section = raw.get("section")
        if section not in SECTIONS:
            raise ValueError(f"bad profile section: {section!r}")
        kind = raw.get("kind") or "explicit_info"
        if kind not in KINDS:
            raise ValueError(f"bad profile kind: {kind!r}")
        item = clean_item(raw, section)
        if item is None:
            dropped_evidence += 1
            continue
        if G.sensitive_kind(item["text"], "USR"):
            dropped += 1
            continue
        item["kind"] = kind
        # Weak trait inference is not a standing fact yet: park it as pending.
        if kind == "implicit_traits" and len(item["evidence_ids"]) < 2:
            pending.append(item)
        else:
            profile.append(item)

    for raw in doc.get("pending") or []:
        item = clean_item(raw, "Standing preferences")
        if item is None:
            dropped_evidence += 1
            continue
        if G.sensitive_kind(item["text"], "USR"):
            dropped += 1
            continue
        pending.append(item)

    for raw in doc.get("do_not_record") or []:
        # Sensitive topic text is the POINT here: naming it to exclude it.
        item = clean_item(raw, "Do not record")
        if item is None:
            dropped_evidence += 1
            continue
        # Deterministic DNR law (live precision sample, 2026-12-16): sensitive facts merely
        # EXISTING in the store are not a do-not-record request - the model filed 5 inferred
        # topics from exactly that. When evidence texts are available, at least one cited
        # fact must itself carry an explicit do-not-record request.
        if evidence_texts is not None and not any(
                _DNR_RE.search(evidence_texts.get(i, "")) for i in item["evidence_ids"]):
            dropped_evidence += 1
            continue
        dnr.append(item)

    for raw in doc.get("skill_updates") or []:
        # ValueError propagates: whole reflection refused, nothing filed.
        skills.append(parse_skill_json(json.dumps(raw), case_ids))

    # Sparsity caps (review fix from the first live run: the model filed 139 of 188 facts
    # as profile items). The prompt asks for sparsity; the parser enforces it regardless.
    dropped_cap = (max(0, len(profile) - 10) + max(0, len(pending) - 10)
                   + max(0, len(dnr) - 5))
    return {"profile": profile[:10], "pending": pending[:10], "do_not_record": dnr[:5],
            "skill_updates": skills, "dropped_sensitive": dropped,
            "dropped_evidence": dropped_evidence, "dropped_cap": dropped_cap}


def _norm(text) -> str:
    return " ".join(str(text or "").casefold().split())


def merge_pending(existing_payloads, item) -> dict:
    """Merge a pending item into a matching existing pending proposal payload
    (normalized text equality); otherwise return the item with defaults."""
    for payload in existing_payloads or []:
        if not isinstance(payload, dict):
            continue
        if _norm(payload.get("text")) != _norm(item.get("text")):
            continue
        return {
            "text": item.get("text"),
            "evidence_ids": sorted(set(payload.get("evidence_ids") or []) | set(item.get("evidence_ids") or [])),
            "section": payload.get("section") or item.get("section", "Standing preferences"),
            # review fix: our own pending payloads carry item_kind, not kind
            "kind": payload.get("item_kind") or payload.get("kind") or "explicit_info",
        }
    return {
        "text": item.get("text"),
        "evidence_ids": sorted(item.get("evidence_ids") or []),
        "section": item.get("section", "Standing preferences"),
        "kind": item.get("kind", "explicit_info"),
    }


def _endpoint(url) -> str:
    u = str(url).rstrip("/")
    if u.startswith(":"):
        u = "http://localhost" + u
    if not u.startswith(("http://", "https://")):
        u = "http://" + u
    return u


def _post(url, body) -> dict:
    """POST one JSON body to {url}/memory; RuntimeError on non-ok or error body."""
    req = urllib.request.Request(
        _endpoint(url) + "/memory",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read().decode("utf-8", "replace")
        status = resp.status
    try:
        out = json.loads(raw) if raw else {}
    except Exception:
        out = {"raw": raw}
    if not (200 <= status < 300) or (isinstance(out, dict) and out.get("error")):
        raise RuntimeError(f"POST /memory failed ({status}): {raw[:500]}")
    return out if isinstance(out, dict) else {"result": out}


def _skill_text(skill) -> str:
    """Compose skill proposal text; P.skill_text is the canonical composer."""
    args = (skill.get("name", ""), skill.get("description", ""),
            skill.get("trigger", ""), skill.get("steps", []),
            skill.get("key_insight", ""))
    try:
        return P.skill_text(*args)
    except TypeError:
        try:
            return P.skill_text(skill)
        except TypeError:
            return "\n".join(x for x in (args[1], args[2], "; ".join(args[3])) if x)


def propose_all(url, parsed, cases_by_id, existing_pending=(), post_fn=None, today=None) -> list[dict]:
    """File every parsed item as a PROPOSAL (never an active row).

    post_fn is single-arg: post_fn(body) -> response body dict. The default
    binds url via closure and POSTs to {url}/memory. Results are collected in
    order: profile, pending, do_not_record, skill_updates.
    """
    if post_fn is None:
        def post_fn(body, _url=url):
            return _post(_url, body)
    today = today or date.today().isoformat()
    results = []

    def body_for(payload, kind, scope, confidence, evidence_ids, extra_evidence=None):
        evidence = {"memory_ids": list(evidence_ids)}
        if extra_evidence:
            evidence.update(extra_evidence)
        return {"op": "propose", "kind": kind, "scope": scope, "payload": payload,
                "evidence": evidence, "confidence": confidence}

    for item in parsed.get("profile") or []:
        payload = {"text": item["text"], "section": item.get("section", "Standing preferences"),
                   "item_kind": item.get("kind", "explicit_info"),
                   "evidence_ids": item["evidence_ids"],
                   "provenance": {"tool": "m12_reflect", "date": today}}
        results.append(post_fn(body_for(payload, "profile", "user", 0.8, item["evidence_ids"])))

    for item in parsed.get("pending") or []:
        merged = merge_pending(existing_pending, item)
        observations = len(merged["evidence_ids"])
        payload = {"text": merged["text"], "section": merged["section"],
                   "item_kind": "explicit_info", "evidence_ids": merged["evidence_ids"],
                   "observations": observations,
                   "provenance": {"tool": "m12_reflect", "date": today}}
        if observations < 2:
            payload["pending"] = True
        # Item 33 (client side): the server dedupe merges `evidence` but NEVER the payload,
        # so the stored row keeps its stale pending=True / evidence_ids=[first] forever.
        # Sending the full merged union in evidence.memory_ids + an explicit observations
        # count is the signal m14 can trust (>=2 in evidence.memory_ids promotes despite
        # the stale flag). A server fix - dedupe merging payload.evidence_ids and clearing
        # pending at >=2 - is still the proper long-term cure (see report).
        results.append(post_fn(body_for(payload, "profile", "user", 0.5, merged["evidence_ids"],
                                         extra_evidence={"observations": observations})))

    for item in parsed.get("do_not_record") or []:
        payload = {"text": item["text"], "section": "Do not record",
                   "item_kind": "do_not_record", "evidence_ids": item["evidence_ids"],
                   "provenance": {"tool": "m12_reflect", "date": today}}
        results.append(post_fn(body_for(payload, "profile", "user", 0.9, item["evidence_ids"])))

    for skill in parsed.get("skill_updates") or []:
        source_ids = list(skill.get("source_ids") or [])
        scopes = {cases_by_id[i]["scope"] for i in source_ids if i in cases_by_id}
        if len(scopes) != 1:
            results.append({"skipped": "mixed-scope sources", "name": skill.get("name")})
            continue
        scope = scopes.pop()
        conf = skill.get("confidence", 0.5)
        # payload text is REQUIRED for proposal dedupe (idempotency).
        payload = {"text": _skill_text(skill)[:2000],
                   "name": skill["name"], "description": skill["description"],
                   "trigger": skill["trigger"], "steps": skill["steps"],
                   "key_insight": skill.get("key_insight", ""), "confidence": conf,
                   "source_ids": source_ids, "cluster_key": P.cluster_key(scope, source_ids),
                   "quality": conf, "maturity": 0.6,
                   "evidence": {"kind": "distilled_from_cases", "ref": ",".join(str(i) for i in source_ids)},
                   "scope": scope}
        body = body_for(payload, "skill", scope, conf, source_ids)
        body["provenance"] = {"tool": "m12_reflect", "date": today}
        results.append(post_fn(body))
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Weekly offline reflection -> memory proposals.")
    ap.add_argument("--dir", default=os.environ.get("STRATA_STORE", "/tank/store/memory-eval"))
    ap.add_argument("--url", default=os.environ.get("STRATA_URL") or "http://127.0.0.1:8006")
    ap.add_argument("--apply", action="store_true", help="file proposals (default dry-run)")
    ap.add_argument("--dry-run", action="store_true", help="no model call: load + counts only")
    ap.add_argument("--facts-limit", type=int, default=200)
    ap.add_argument("--cases-limit", type=int, default=100)
    ap.add_argument("--idle-window", type=int, default=240)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--no-idle-gate", action="store_true")
    args = ap.parse_args(argv)
    args.url = _endpoint(args.url)   # review fix: ":8006" is not a URL m17's ask/gate can open

    conn = attach(args.dir)
    try:
        inputs = load_inputs(conn, facts_limit=args.facts_limit, cases_limit=args.cases_limit)
    finally:
        conn.close()
    print(f"inputs: facts={len(inputs['facts'])} cases={len(inputs['cases'])} skills={len(inputs['skills'])}")

    if args.dry_run:
        print(f"prompt chars: {len(build_prompt(inputs))}")
        return 0

    if not args.no_idle_gate:
        try:
            idle = wait_for_idle(args.url, args.idle_window, args.max_wait, args.interval)
        except Exception as exc:
            print(f"idle gate failed: {exc}")
            return 1
        if not idle:
            print("idle gate: store not idle within max-wait; aborting")
            return 1

    text = ask(args.url, build_prompt(inputs))
    fact_ids = {f["id"] for f in inputs["facts"]}
    case_ids = {c["memory_id"] for c in inputs["cases"]}
    cases_by_id = {c["memory_id"]: c for c in inputs["cases"]}
    parsed = parse_reflection(text, fact_ids, case_ids,
                              evidence_texts={f["id"]: f["text"] for f in inputs["facts"]})
    print(f"parsed: profile={len(parsed['profile'])} pending={len(parsed['pending'])} "
          f"do_not_record={len(parsed['do_not_record'])} skill_updates={len(parsed['skill_updates'])} "
          f"dropped_sensitive={parsed['dropped_sensitive']}")

    if not args.apply:
        print("dry-run parse only - pass --apply to file proposals")
        return 0

    resp = _post(args.url, {"op": "proposals", "status": "proposed", "kind": "profile", "limit": 200})
    # The stored payload goes stale on dedupe (evidence_ids stays at the first filing);
    # the row's evidence.memory_ids carries the merged union. Fold both together here so
    # merge_pending unions ALL prior observations, not just the first filing's.
    existing_pending = []
    for row in resp.get("proposals") or []:
        payload = row.get("payload") or {}
        if not payload.get("pending"):
            continue
        ev = row.get("evidence") or {}
        merged_ids = sorted({int(i) for i in (payload.get("evidence_ids") or [])}
                            | {int(i) for i in (ev.get("memory_ids") or [])})
        existing_pending.append({**payload, "evidence_ids": merged_ids})
    results = propose_all(args.url, parsed, cases_by_id, existing_pending)
    for r in results:
        print(json.dumps(r, ensure_ascii=False)[:300])
    filed = sum(1 for r in results if isinstance(r, dict) and "skipped" not in r)
    print(f"filed {filed} proposals ({len(results) - filed} skipped)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())