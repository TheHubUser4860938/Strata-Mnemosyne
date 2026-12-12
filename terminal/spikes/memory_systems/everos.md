# EverOS 1.8 (EverMind-AI) — Markdown as the source of truth, the cascade, and the agent track

**Clone:** `https://github.com/EverMind-AI/EverOS` @ `15e2cece` (branch `main`, HEAD dated **Thu Dec 10
12:30 2026**, `fix(cascade): batch deprecation propagation by survivor (#701)`), read locally at
`/tmp/opencode/research/EverOS`. `src/everos/` = **443 .py files, 76,515 lines** (measured today:
`find src/everos -name '*.py' | wc -l`, `… -exec cat {} + | wc -l`); `tests/` = **531 test files,
4,199 test functions** (measured the same way over `^def test_` / `^async def test_`); `docs/` = 30
markdown files; plus `benchmarks/`, `use-cases/`, `examples/`, `verification/` (TLA+), `deploy/`,
`scripts/`, `CHANGELOG.md`, `CLAUDE.md`.
**License:** Apache-2.0 (`LICENSE`), unchanged from the v1.0.0 tree.
**Stars / forks / issues:** **14,084 / 997 / 52** (fetched 2026-12-10 via the `github` MCP,
`search_repositories owner:EverMind-AI`; the 52 is the API's `open_issues_count`, which counts pull
requests too). Created 2025-10-28.
**Version / cadence:** `pyproject.toml:3` says `version = "1.8.0"`; `CHANGELOG.md` carries **23 dated
releases**, `1.0.0` 2026-06-03 → `1.8.0` 2026-11-25, and **17 commits dated 2026-12-10** (measured:
`git log --since="2026-12-10 00:00" --oneline | wc -l`). Four releases in the fourteen days 2026-11-11 →
2026-11-25 (1.6.0, 1.7.0, 1.7.1, 1.8.0). This is the maintained tree the prior file predicted.
**Self-description, verbatim** (`README.md:40-44`, prose-claim): "EverOS is a Python library and
local-first memory runtime for agents and makers. It gives one portable memory layer across coding
assistants, apps, devices, and workflows from day one. It stores conversations, files, and agent
trajectories as readable Markdown, then syncs local SQLite and LanceDB indexes for fast retrieval and
self-evolving reuse."
**Published numbers** (`README.md:93-101`, `benchmarks/locomo.md:21-26`, prose-claim; the LoCoMo
figures are re-judged against the audit — §8): LoCoMo 1,540 questions **94.61** (best of three
`agentic` runs, mean 93.03 original / 94.00 re-judged), **LongMemEval 500 questions 94.00** (answer
`google/gemini-3.6-flash`, decider `qwen3.6-27B`), EverMemBench 2,400 **66.67**, SubtleMemory 1,522
**71.75**.

**The split that defines this tree.** The algorithms are not in this repo. They are eight published
packages pinned together at `pyproject.toml:105-112` — `everalgo-core 0.7.0`, `everalgo-boundary
0.5.0`, `everalgo-agent-memory 0.6.0`, `everalgo-user-memory 0.10.1`, `everalgo-rank 0.5.0`,
`everalgo-clustering 0.3.0`, `everalgo-knowledge 0.3.0`, `everalgo-parser 0.3.0`. EverOS is the
runtime around them: storage, cascade, queue, API, config, benchmarks. I downloaded and unpacked the
wheels (`pip download --no-deps` into `/tmp/opencode/research/everalgo_pkgs/x/`) and read the
extraction and ranking code there, because **every prompt contract in this system lives in the
library, not the repo** — the case prompt, the skill prompt, the sufficiency judge, the fusion
functions. Cited below as `everalgo/…`.

**What carried over from `evermemos.md`** (the v1.0.0 four-database read): the boundary decision as
the first move (§1 there, §5 here), the episode as the mid-grain narrative unit, the atomic fact as
our `fact` lane, the profile as one object with typed items, RRF fusion over a lexical arm and a
vector arm, and the sufficiency-judge second round. **What changed:** four daemons → two embedded
stores plus canonical markdown (md → SQLite state → LanceDB index, all rebuildable from md); nine
memory types → **seven cascade kinds** (`registry.py:94-142`) plus a SQLite-only `memcell` ledger;
`semantic` foresight (ten predictions per episode, `evermemos.md` §4) → **removed in 1.7.1**
(`CHANGELOG.md:491`, `:617-624` "no route ever returned its output"); ≈9 LLM calls per boundary → **2 on the
request path** (language, then episode) with the rest on an event bus (§1); the profile-with-slots
merger → a two-bucket profile (`explicit_info` / `implicit_traits`) folded ten episodes per call (§4);
served RRF k=60 vs eval k=40 → the same two numbers, now per path (§5); the `id(doc)` fusion dedupe
defect → gone (fusion keys on `doc.id`, `everalgo/rank/fusion.py:32-43`).

---

**Source classes used below:** *measured* = run on this box today (the vault timings, the RRF
simulation, the file counts); *read-in-code* = a file:line I opened; *prose-claim* = their docs
say it; *unconfirmed static analysis* = read and reasoned about, not run.

**Comparative question for this file (as briefed):** EverOS 1.8 is the maintained tree — Markdown as
the canonical source of truth, synced by a cascade watcher into SQLite + LanceDB, with a user track
(episodes/profile) and an agent track (cases/skills), plus background reflection. Strata is
Postgres-canonical with a one-way markdown projection into a vault. What does the maintained EverOS do
that we have no mechanism for, and which of it ports to one Postgres?

**The short answer, up front (§1, §2, §3): the load-bearing mechanism is the entry-keyed projection
queue, and it is portable.** The unit on disk is not "one file per memory" — it is a **daily log per
owner per kind** (`episodes/episode-2026-06-01.md`), inside which each memory is an entry bracketed by
`<!-- entry:ep_20260601_00000001 -->` markers (`docs/storage_layout.md:214-220`). The entry id is the
immutable join key, the file is a date bucket, and a human editing one paragraph edits one entry whose
identity does not move. The cascade turns that edit into a search update through a **durable SQLite
queue** (`md_change_state`) and a **content digest over only the content-bearing fields** of the entry
(`_daily_log_base.py:11-16`): editing `session_id` costs nothing, editing `Content` costs exactly one
embed call and one row upsert, and every other entry in the day file is untouched
(`_daily_log_base.py:170-185`). That is the precise mechanism difference from our vault: our note name
is `{row_id} {slug of the text}.md` (`m10_vault.py:105-106`), so a human edit changes the text, which
changes the slug, which supersedes the row into a **new id and a new filename** (`m10_vault.py:411-456`),
and the catch-up is a whole-tree pass — measured today on this box: **8.78 s** for a full dry
projection over 4,813 facts into 7,268 owned files, 0.20 s for `--lint` (`.venv/bin/python
tools/m10_vault.py --out ~/vaults/strata --dry`, `--lint`). Our read is instant (the write *is* the
index); their edit is cheap (the file *is* the row). Both are defensible; we have never measured ours.

**Is anything here worth incorporating? Yes — five things, ranked by payoff per unit of cost.**
(1) **The atomic-fact MaxSim lane plus LR-calibrated fusion**: recall 200 child rows by ANN, max-pool
the child's cosine onto its parent, fuse three arms, then score the survivor with a **fitted logistic
regression** on `(cosine, bm25)` — `logit = 6.2747·cos + 0.09395·bm25 − 4.858`
(`everalgo/rank/weight.py:74-80`, `everalgo/rank/fusion.py:94-108`), which gives a `[0,1]` score a
`min_score` floor can filter on (`manager.py:15-20`, `hierarchy.py:6-15`). Cheap, and it is exactly
what our retrieval-only arm measures.
(2) **The case → cluster → skill pipeline as a growth mechanism for our 24 hand-written skills**: a
case is `{task_intent, approach, key_insight, quality_score}` distilled from one trajectory
(`models.py:239-249`), a skill is a named `SKILL.md` with `{confidence, maturity_score,
source_case_ids, cluster_id}` (`models.py:400-415`), and the merge rule is arithmetic, not vibes:
coverage ≥ 60% of an existing skill's core steps → update, else add; add = confidence 0.5, promotion
from `## Potential Steps` to `## Steps` = 0.6, new decision branch = +0.1 (cap 0.95), contradiction =
−0.2 (`everalgo/agent_memory/prompts/skill_success.py:81-110`).
(3) **Benchmark integrity**: two scores per run against a third-party gold audit
(`benchmarks/README.md:340-366`), per-run scores printed, and an IR metric set that grades **the list
the answer model actually sees** with the nDCG IDCG bug fixed (`benchmarks/metrics/ir.py:1-19`).
(4) **The OME run ledger and the stale-event gate** — every background run recorded with
`{strategy, status, attempt, event_payload, max_retries_snapshot}`, `RUNNING → SUCCESS | FAILED |
DEAD_LETTER | CRASHED` (`infra/ome/records.py:21-60`), and a per-event verdict `run` / `discard` so a
purge retires queued work that is already stale (`infra/ome/gate.py:1-30`).
(5) **The per-task model router as a named config surface with a resolved-value printout**: twelve
tasks (`boundary, language, episode, summary, atomic_fact, profile, reflection, agent_case,
agent_skill, knowledge, search, decider`) at `config/settings.py:264-285`, each taking any `[llm]`
field, with per-task *defaults* that are not `[llm]`'s (`settings.py:286-330`) and `everos config show`
printing what each task resolves to and which section it came from (`config/default.toml:115-120`).

---

## 1. The storage model — md is the truth, SQLite is state, LanceDB is a projection

Three pieces, one rule (`docs/how-memory-works.md:24-39`, code confirms): **Markdown is the source of
truth; SQLite and LanceDB are derived and rebuildable.** "Delete the entire `.index/` directory and no
memory is lost."

| Layer | Backed by | Holds | Rebuildable |
|---|---|---|---|
| Markdown + YAML frontmatter | plain `.md` under `<root>/<app>/<project>/…` | the memory content, the only portable asset | it *is* the truth |
| SQLite (`aiosqlite`) | `.index/sqlite/system.db`, `ome.db`, `ome.aps.db` | coordination only: `md_change_state` (the cascade queue), `memcell` (the boundary ledger), `unprocessed_buffer`, `conversation_status`, `cluster`, `memorize_inbox`, `sender_name`, `purge_job`, `reflection_report` | from md, **except** `unprocessed_buffer`: messages received and not yet extracted exist nowhere else (`docs/cascade_runbook.md:278-283`) |
| LanceDB (Arrow) | `.index/lancedb/<kind>.lance` | the per-kind business rows: vectors + BM25 token columns + scalar filter columns, keyed `(app_id, project_id, id)` | fully, from md |

The file granularity, verbatim from the tree (`docs/storage_layout.md:22-56`):

```
<root>/<app_id>/<project_id>/
  users/<user_id>/user.md                              single-file rewrite  (profile)
  users/<user_id>/episodes/episode-<YYYY-MM-DD>.md     daily-log append     (episodes)
  users/<user_id>/.atomic_facts/atomic_fact-<date>.md  daily-log append     (atomic facts)
  agents/<agent_id>/.cases/agent_case-<date>.md        daily-log append     (cases)
  agents/<agent_id>/skills/skill_<name>/SKILL.md       skill-named dir      (skills, + references/ scripts/)
  knowledge/<category_id>/<title>/index.md, <N>_<slug>.md                   (the wiki)
```

Seven cascade kinds registered (`infra/cascade/registry.py:94-142`); `foresight` is a **retired** kind
whose table and `.foresights/` folder are dropped at startup (`cascade/models.py:17-23`). Scope
(`app_id`, `project_id`) is carried by the **path**, not the frontmatter, and recovered by the path
parser (`_daily_log_base.py:134-135`, `storage_layout.md:16-20`).

**An entry's identity** is `<prefix>_<YYYYMMDD>_<8-digit sequence>` — `ep_20260601_00000001` — allocated
per file, per day, per scope, under a per-path lock (`storage_layout.md:222-240`). It is **not
globally unique**: the same id exists in two users' day files, so every join in the system is
`(app_id, project_id, owner_id, entry_id)` and the index row id is `<owner_id>_<entry_id>`
(`storage_layout.md:234-237`). This is the price of the daily log, paid once, in a documented
composite key.

**What is the truth on a cold start, and what happens when the two disagree.** md is. Disagreement is
handled by four mechanisms, all read in code:
1. **The watcher** enqueues every `.md` create/modify/delete/move into `md_change_state`
   (`cascade/watcher.py:129-188`), and a late event for a vanished path is downgraded to `deleted`
   because "disk is the truth" (`watcher.py:174-182`).
2. **The scanner** re-walks the whole tree every 30 s (`cascade/scanner.py:9-11`) and runs a **pure
   reconcile function** (`cascade/reconciler.py:70-152`) that emits added / modified / deleted, with
   the `failed` rows split by `retryable` so an unrecoverable md is not re-enqueued on every sweep
   (`reconciler.py:121-122`). `stat()` errno classes are load-bearing: ENOENT is a real deletion, any
   other `OSError` aborts the whole sweep, because a partial scan silently deletes — the symptom is
   recorded: FD exhaustion on 2026-05-28 marked 8 healthy files deleted and cleared their index rows
   (`scanner.py:147-169`).
3. **The handler** re-derives truth from the file, not from the event: it parses the md, fetches
   existing rows for that `md_path` (limit 10,000, vectors skipped — `_daily_log_base.py:129-133`),
   diffs by digest, upserts changed, deletes rows the file no longer names
   (`_daily_log_base.py:150-155`).
4. **Startup schema verification** compares LanceDB column **names and Arrow types** against the
   Pydantic schema and fails the boot with a named recovery command; the type check exists because a
   name-only check waved through a `string` column where a 1024-d `fixed_size_list` was declared, and
   it detonated later inside `merge_insert` as `LanceError(IO): Spill has sent an error`
   (`docs/cascade_runbook.md:253-283`).

**Head-to-head with the vault + `--pull`.** The mechanism difference is *where identity lives*.

| | EverOS 1.8 | Strata |
|---|---|---|
| the row | the md entry, keyed by `entry_id` inside a date-named file | the Postgres row, keyed by `id` |
| the other copy | the index, derived by a durable queue | the vault note, derived by a batch projection |
| a human edit | an in-place UPDATE of the same `entry_id`; the watcher enqueues, the digest decides, one entry re-embeds | `--pull` compares lines, then **supersedes**: `remember(new)` + `invalidate(old)`, so a new row id and a new `{id} {slug}.md` filename (`m10_vault.py:411-456`) |
| cost of an edit, retrieval | sub-second index lag, 10-15 s under load (`docs/how-memory-works.md:299-311`), plus a LanceDB 0.34 quirk: a row written since the last 60 s optimize can be missing from BM25 when the term repeats in it (`how-memory-works.md:171-177`) | zero: the write is the row, both arms read Postgres |
| cost of an edit, the file | zero: no rename, no second copy | a full projection pass, **8.78 s** measured on 4,813 facts → 7,268 owned files |
| git / diffability | the daily log diffs cleanly per day; one file per owner per day keeps the count low | one note per fact, filename churns with the text; a git history of the vault is a history of renames |
| the scar | `deprecated_by` on the index row, written from the file's frontmatter map (`storage_layout.md:271-274`); "no one-click rollback yet" (`docs/reflection.md:328`) | `correct` supersedes exactly one parent, `purge` keeps a sha256 + 200-char head in the `purges` ledger |

The thing they buy and we do not: **a memory's identity is stable across every text edit**, because
the id is a marker in the file, not a function of the text. The thing we buy and they do not: the
read path is the write path, so there is no index-lag window to reason about.

## 2. The cascade — a durable projection queue, with the measurements in the comments

A cascade event is one `md_change_state` row: `(md_path, kind, change_type ∈ added|modified|deleted,
mtime, status ∈ pending|processing|done|failed, retryable, retry_count, lsn)`
(`reconciler.py:49-67`, `sqlite/_tables/md_change_state.py:82-85`). The `lsn` is a global monotonic
`MAX(lsn)+1` per upsert; the gap between `MAX(lsn)` and the last processed lsn **is the queue lag**,
printed by `everos cascade status` (`docs/cascade_runbook.md:36-56`).

**What triggers a rebuild.** Three tiers, deliberately redundant: the watcher (inotify/FSEvents,
observer timeout **0.1 s** — the watchdog default of 1 s batches a whole window and "would leave a
full second of stale rows behind every md change", `watcher.py:61-66`, commit `3705655e` #697); the
30 s scanner sweep for events the watcher misses (files created while down, `cp`, WSL2/network mounts,
`scanner.py:3-17`); and `everos cascade sync [PATH]` / `--force-all` for when no server runs
(`docs/cascade_runbook.md:115-160`).

**What a *survivor* is, and how deprecation propagates.** Reflection merges several episodes into one
narrative; the merged episode is the survivor. The mapping lives in the day file's frontmatter —
`deprecated_entries: {ep_20260810_0001: ep_20261010_0042, …}` — and the cascade **reconstructs the
`deprecated_by` column from it on every sync and every rebuild** (`_daily_log_base.py:298-315`,
`docs/reflection.md:181-191`). Commit `15e2cece` (#701) is the fix, and its comment is the whole
lesson: one commit per row, a few thousand concurrent single-row updates, and "the write lock's budget
counts **the wait for the lock** as well as the write", so the tail timed out — and a timeout was
caught per row and logged at warning, "which left the md file saying a fact was superseded while the
index still called it live". Now: group by survivor, chunk 200 rows per commit, 8 commits in flight,
and a failed group **raises** so the run is not recorded clean (`_MARK_CHUNK`, `_MARK_CONCURRENCY`,
`_daily_log_base.py:78-82,320-351`).

**What a file edit costs, from the code path** (unconfirmed static analysis — I did not run it): one
inotify event → one SQLite upsert (serialized behind a per-handler `asyncio.Lock`, because watchdog
synthesises duplicate `created` events on Windows and a late duplicate put an old mtime back on the
row, 1 run in 4 — `watcher.py:120-127`) → up to 1 s poll → the handler reads the file, lists existing
rows for that path, digests every entry, embeds only the changed ones in **one batch call** (the
per-entry fan-out queued N single-input requests ahead of the interactive query embedding, issue #486
— `_daily_log_base.py:196-203`), upserts, and propagates deprecations. The digest covers only
`content_change_keys`: episode = `Subject`, `Summary`, `Content` (`_projections/episode.py:55-59`),
atomic fact = `Fact` only (`_projections/atomic_fact.py:43-45`); audit fields (`owner_id`,
`session_id`, `timestamp`, `parent_id`, `sender_ids`) are excluded, so editing them costs no embed
(`_daily_log_base.py:11-16`). Skills are the exception: their digest covers `name`, `description`,
`confidence`, `maturity_score`, `body` and the concatenated `references/*.md`
(`_projections/agent_skill.py:70-78`), so a confidence bump re-embeds — and `scripts/*` is excluded
because they are runnable artifacts, not retrievable text (`agent_skill.py:1-35`).

**The tuning file is a model of documentation** (`_worker/_tuning.py`, 277 lines, every constant
carrying its measurement): handler concurrency 4, because 50 simultaneous handlers grew a production
replay past 8.29 GiB and did not finish in 80 s, while 1/2/4/8 peaked at 0.26/0.61/0.98/1.73 GiB
(`_tuning.py:21-35`); optimize every 60 s because a 10 s ceiling accrued ~127k index dirs/day and ~7 GB
of empty ones at the reclaim horizon, and a 10 h soak showed search p50 flat (`_tuning.py:39-67`); the
terminal `mark_done` write gets 3 attempts because a single transient `database is locked` leaves a row
in `processing` until restart (#548, `_tuning.py:105-124`); a stall alarm at 120 s of no completions
while rows are in flight, sized from "one embedding call is given 30 s and retried three times"
(`_tuning.py:88-104`); rebuild-conflict backoffs of 10 min / 30 min / 3 h as **a deadline recorded on
the kind, never a sleep**, because the rebuild loop walks kinds sequentially and 7 × 3 h would outlast
the cadence (`_tuning.py:158-177`); loop supervision with a restart budget that **resets per incident**
after 60 s of stable run, mirroring systemd's `StartLimitIntervalSec` (`_tuning.py:179-213`).

**Against our supersession + cart rotation.** One `correct` supersedes exactly one parent, in the same
transaction, and the tier-2 cart rotates only on a persona-file edit (one 72,230-token cold prefill,
26.0 s, measured 2026-12-01). Theirs is the mirror: cheap per-entry writes, an eventually-consistent
read, and a queue whose lag is a first-class, printed, alertable number. **The number we do not have
is ours:** how long a human edit in Obsidian takes to become retrievable, and how many vault writes a
day a digest-keyed projection would skip. The queue shape ports to Postgres exactly:
`vault_state(path, entry_id, content_sha256, mtime, status, retryable, retry_count, lsn)` + a worker
claiming `WHERE status='pending' ORDER BY lsn` with `FOR UPDATE SKIP LOCKED`.

## 3. The agent track — cases, clusters, skills (the section that changes our design)

**A case is a compressed record of how one task was solved.** Extracted from one agent memcell by an
11-step pipeline (`everalgo/agent_memory/case.py:132-244`): strip the head, structural pre-filter,
**≥3 tool-call rounds** required, heuristic trim, over-size bail at 200k tokens, selective LLM
pre-compression of the largest tool-output groups, an LLM worth-extracting filter (auto-passed above
20 tool-call rounds), then one LLM compress. Output: `{task_intent ≤50 tokens, approach ≤1000 tokens,
key_insight ≤40 tokens, quality_score 0..1}`. The prompt is worth reading whole
(`everalgo/agent_memory/prompts/case_compress.py:29-90`); the load-bearing lines:

- `approach` must preserve **verbatim**: shell commands, function signatures, config values, regex,
  SQL, file paths, key error strings, numeric results; compress tool output to one line, note
  repetition counts.
- `key_insight` is "the pivotal moment that a different agent lacking this insight would fail at …
  **Strategy transitions are the highest-value insights** … A key_insight that merely describes what
  was done is WRONG."
- `quality_score` rubric is outcome-only: "Score based on the FINAL state of the deliverable, not the
  journey. A task that explored 10 approaches but produced no output = low score … A well-structured
  approach that was never executed is NOT a partial success."

The filter prompt (`prompts/case_filter.py:23-59`) judges **two independent signals**, precision over
recall, default False: `has_exploration` (hard-won discovery — "the agent went down a *wrong* path and
had to reverse" — or a transferable pattern) and `has_user_correction` (excluding "ok / thanks / 好的";
a real correction needs ≥2 user messages). It explicitly de-values fact-finding: "tracing a call chain
or a startup path, a single `git log` for provenance" does not qualify. That is a written answer to
"which of my sessions are worth learning from", which we have never written down.

**The admission gate** (opt-in, `[agent_memory] case_gate_enabled`, `default.toml:329-335`) replaces
the complexity filters with a **probability of correct completion**: one judge call returning P(true),
admitted at ≥ **0.70**, and conversations whose untrimmed OpenAI-wire JSON exceeds **50,000 tokens**
bypass the judge entirely (`gate.py:59-95`). The decision travels with the case as `case_gate` with its
own provenance (`method`, `input_tokens`, `success_probability`), validated on read (`gate.py:68-95`,
`149-157`), and an admitted case is skill-worthy whatever its diagnostic quality score
(`gate.py:160-169`).

**Clustering.** Cases are clustered per agent, per `(app, project)` — `trigger_skill_clustering` embeds
the case's `task_intent`, builds a size-1 cluster, and asks the LLM (`acluster_by_llm`) to merge it
into an existing cluster, under a partition lock; a replay finds the case already in `members` and does
not double-fold (`strategies/trigger_skill_clustering.py:91-126`). User episodes are clustered
**geometrically** instead — cosine ≥ `threshold 0.65` and |Δt| ≤ `time_window_days 7.0`
(`default.toml:353-359`, `strategies/trigger_profile_clustering.py:1-9`). The cluster object is the
same one `evermemos.md` §7 item 8 recommended: `{centroid, count, last_ts, preview, members}`
(`models.py:418-433`).

**A skill is a directory.** `skills/skill_<name>/SKILL.md` with frontmatter
`{name, description, confidence, maturity_score, source_case_ids, cluster_id}` and a markdown body;
`references/*.md` are concatenated into the indexed `content`, `scripts/*` are not indexed
(`_projections/agent_skill.py:1-35`). **The embedding anchor is `name + "\n" + description`, not the
body** — "name belongs in the retrieval anchor too" (`agent_skill.py:26-28`).

**How a skill is grown** (`strategies/extract_agent_skill.py:1-72,124-222` +
`everalgo/agent_memory/skill.py:127-272`): one run per fresh case, after its cluster is updated. The
prompt gets the target case, at most **10 existing relevant skills in this cluster**, and at most **9
supporting cases** hydrated from those skills' `source_case_ids` and ranked `(quality_score desc,
timestamp desc)` (`extract_agent_skill.py:100-118,328-358`). Three prompt branches by quality:
admitted-gate, success (≥0.5), failure (<0.5) (`skill.py:211-220`). The model returns
`{"operations": [add|update|none], "update_note"}` and the ops are applied in memory
(`skill_ops.py`). The rules it is given:

- **Overlap check before every decision**: list the new case's core steps, list the skill's, compute
  coverage = covered / total; **≥60% → update, <60% → add, uncertain → update**
  (`prompts/skill_success.py:81-90`).
- **Confidence is anchored, not free**: add 0.5; hypothesis → verified promotion (`## Potential Steps`
  rewritten as `## Steps`) 0.6; update with a new decision branch existing + 0.1 cap 0.95; confirming
  update + 0.05; contradicting case −0.2 and the contradiction goes into `## Pitfalls`
  (`skill_success.py:94-110`).
- **Anti-bloat is explicit and structural**: description ≤150 tokens and <500 chars, ending in
  `Keywords:` with up to 10 general terms; content ≤2000 tokens, **max 5 steps, max 2 examples per
  step, max 4 pitfalls**, "FORBIDDEN to stuff dozens of case-specific terms … inside a single
  parenthetical" (`skill_success.py:47-75`). The failure branch writes `## Potential Steps` (only steps
  that demonstrably progressed) + mandatory `## Pitfalls`, "generic warnings … not directly traceable
  to a failure in this case" forbidden (`prompts/skill_failure.py:43-62`).

**Retire is not implemented, and their docstring says why.** A retire op comes back as an ordinary
skill carrying `confidence < retire_confidence` (default 0.1), so a retirement persists: it stays in
markdown, stays in the next run's prompt, stays searchable. Honouring it means choosing between
deleting the directory — handing an LLM-produced score the authority to destroy the source of truth —
and a `retired` flag that enumeration, cascade and search would all have to filter on. "That is a
design decision, not an omission to patch over, so it is deferred and stated here"
(`extract_agent_skill.py:51-64`).

**Three engineering lessons in this file that are ours for the taking:**
1. **md-first for existence, index for ranking, never the reverse.** The skill store's
   `list_by_cluster` decides "which skills exist in this cluster"; the index only orders them, because
   a stale index made the LLM emit `add()` for a skill that already existed on disk and silently
   clobbered it (`extract_agent_skill.py:14-24,251-288`). Our vault projection is one-way today; a
   `--pull` that reads back must not consult a derived cache for existence.
2. **Carry the payload on the event bus, not through the index.** The target case rides the
   `SkillClusterUpdated` event so the strategy "never races cascade indexing" — the old code probed the
   index, raised a retry-class error, and under sustained lag dead-lettered the case so it was never
   distilled (`extract_agent_skill.py:7-14`).
3. **Reap the renamed directory.** A skill's `id` survives a rename while it is addressed by `name`,
   so an update writes the new path and the old one must be deleted, or the next run sees its own stale
   copy as a second skill and emits `add` on top of it (`extract_agent_skill.py:400-448`).

**Do we lack a mechanism for growing skills? Yes.** We have 24 hand-written skills (descriptions riding
every request, bodies on demand) and a 15,755-line prose journal. There is no step that turns "this
evening's debugging path" into a named, versioned, retrievable procedure with a confidence that moves.
The port is small because our harness already has the surface: a `CASE` shelf (five columns, the
`models.py:239-249` shape) written by the clerk from tool-call turns, the existing k=8 kNN graph
(0.423 s, 0 tokens) as the cluster trigger, and one clerk sub-call per cluster implementing the
coverage-≥60% add/update rule, writing `~/Projects/opencode-custom/skills/skill_<name>/SKILL.md` in the
format our loader already reads. Retrieval is nearly free: a skill's description is already injected on
every request.

## 4. Reflection — weekly cluster merges, and the profile batcher

**When:** a cron strategy, default `0 2 * * 1` (Mondays 02:00), **off by default**
(`docs/reflection.md:24-40`, `default.toml` has no `reflect_episodes` — it is in `ome.toml`, hot-reloaded
in ~1-2 s). "Don't run it too often … each run is a lossy LLM merge; repeatedly re-consolidating the
same memories can make the narrative *worse*, not better" (`docs/reflection.md:41-44`).

**What it merges:** clusters of episodes, ≤ **10 clusters per run, largest first**, a cluster eligible
when unconsolidated with ≥2 members, or consolidated and since joined by new ones
(`docs/reflection.md:118-120`, `reflection/orchestrator.py:79`). One LLM merge per cluster, chronological,
"resolve contradictions by keeping the latest state … end with the current state"; a previously
consolidated cluster is **updated incrementally** — only the new fragments are folded into the existing
narrative (`docs/reflection.md:121-126`).

**The two-step ordering is the part to copy.** Merge → write the merged episode → re-extract its atomic
facts → **only then** deprecate the originals and their facts (`docs/reflection.md:127-134`,
`orchestrator.py:1-27`, `strategies/finish_reflection.py`). If fact extraction never succeeds, nothing
is deprecated: the originals stay searchable rather than being replaced by a narrative without facts.
Our merges have no such ordering: a `correct` retires a parent the moment the child lands.

**Cost and versioning.** One LLM call per merged cluster + one embed of the merged episode + one
fact-extraction call; the run is bounded by the cluster cap, not by the store. Output **is** versioned,
in the cheap md way: the merged episode is an ordinary episode with `parent_type: cluster` and
`session_id: null`, so retrieval needs no new path (`docs/reflection.md:145-149`), and the originals
stay in the file with a `deprecated_entries` map. The audit is one row per merge in
`reflection_report`: `{cluster_id, owner_id, app_id, project_id, mode ∈ init|update, source_members,
merged_entry_id, deprecated_fact_count, created_at}` (`models.py:578-605`), queryable with a `sqlite3`
one-liner (`docs/reflection.md:277-293`). No rollback endpoint (docs, line 328).

**The profile, and the batching idea we should steal.** `user.md` is one file per owner, rewritten
whole: `summary`, `explicit_info[]` = `{description, category, evidence, observed_at}`,
`implicit_traits[]` = `{description, trait, basis, observed_at}`, plus two pieces of the extractor's
own state that ride with it and are never indexed: `do_not_record` (topics the owner asked not to be
recorded) and `pending` (pattern items waiting for a later conversation to repeat them)
(`models.py:254-322`, `docs/storage_layout.md:185-199`). Reading a stored profile is lenient — a bare
string is the item with only its `description`, and one bad item is dropped with a
`profile_entry_dropped` warning rather than failing the read (`models.py:324-388`).

The write is batched: `extract_user_profile` fires per owner-episode and folds that episode **plus up
to `max_episodes_per_call - 1` (default 10) of the owner's newer episodes still waiting** into one
call; the runs of the episodes folded along find themselves marked and end without a call, "so a
backlog drains in a fraction of the calls" (`strategies/extract_user_profile.py:1-10`,
`default.toml:176-182`). Sources are **read back from md, not trusted from the index**, and an episode whose
memcell has been deleted is left out (`extract_user_profile.py:26-33`).

**Compared to our clerk + graph pass.** Our clerk: a 30-min systemd timer, gated on `pressure=1` or
`pending>5`, `--batches 2`, 240 s of engine silence; median said→written **6.92 h** (box measurement).
Our LLM graph pass: 3,187 s for 1,183 of 3,819 facts (31% coverage), decode-bound at **273 output
tokens/fact**. EverOS's background work is event-driven (no polling gate), bounded per run by explicit
caps (10 clusters, 10 episodes/call, 10 skills/9 cases in a prompt), and every run leaves a row. The
portable numbers to copy are the caps, not the cron.

## 5. Retrieval — five modes, three lanes, two nested RRFs, an LR calibration

Modes (`search/dto.py:31-50`; `docs/api.md:571-582` documents only four — `llm_multiround` is a code
fact, and the OpenAPI JSON is a checked artifact, `make check-openapi`): `keyword` (BM25 only),
`vector` (ANN), `hybrid` (default), `agentic`, `llm_multiround`. Request defaults worth noting:
`top_k = -1` — unlimited, capped at 100 (`dto.py:99`, `manager.py:120-121`); `radius` = a pre-fusion
cosine floor; `min_score` = a post-fusion floor on the **LR-calibrated** score, honoured only by the
episode hybrid path (`dto.py:100-115`); `include_profile`; `enable_llm_rerank` (agent fusion only —
"episode HYBRID has **no LLM rerank**: the flag is ignored there", `manager.py:15-20`); and today's
`agent_memory_type` selector, `agent_case | agent_skill | null` (`dto.py:88-92`, commit `68771ce4`
#709, whose second commit is the tell: the component guard ran before the case-only dispatch, so a
case-only hybrid search demanded a rerank provider it never used).

**Episode HYBRID, the fusion function with its k** (`search/hierarchy.py:6-15`):

```
lanes:  sparse = BM25 over episodes            pool max(top_k*2, 50)
        dense  = episode vectors               pool max(top_k*2, 50)
        facts  = atomic-fact MaxSim lane       pool 200 facts → max-pooled onto ≤50 episodes
L1 = rrf(sparse, dense)                     # everalgo default k = 60
L3 = rrf(L1, fact_lane)[:top_k]             # k = 60 again; L1's scores are discarded, only its rank survives
L4 = score = cosine_to_lr_score( max(own cosine, best-fact cosine), bm25 )   # sigmoid(6.2747·cos + 0.09395·bm25 − 4.8581)
```
(`hierarchy.py:73,105-122`, `manager.py:141-152`, `everalgo/rank/fusion.py:27-43,94-108`,
`everalgo/rank/weight.py:74-80`.) `top_k` counts **episodes**; an episode carries at most the one fact
its score came from, and that fact is emitted carrying the episode's score
(`hierarchy.py:112-121`, `CHANGELOG.md:493-494`).

**The atomic-fact lane is a parent-propagation, and the density argument is the finding:** "atomic facts
are ~28x denser than episodes, so a long episode whose single mean-pooled vector dilutes a specific
topic is recovered through the matching fact's own embedding" (`recall/maxsim.py:1-9`). Mechanically:
ANN over the fact table, group by `parent_id`, keep the max, sort, take top-k episodes, fetch the
parents, re-score them with the child's score (`maxsim.py:55-85`); with a fallback to the episode's own
vector when no fact carries a parent. Their store: 7,375 episodes and 161,446 atomic facts = 21.9×
(`benchmarks/throughput.md:255-256`) — the ratio is real, the "28×" is rounded up.

**Three RRF k values in one tree, none of them a knob at the fusion layer:** 60 (episode hybrid L1/L3,
the everalgo default), 40 (the agentic path, frozen as `_HYBRID_RRF_K` for benchmark parity,
`search/agentic.py:64`), 60 (`[decider] rrf_k`, `default.toml:167`). `evermemos.md` §5 called the
served-60 vs eval-40 split a defect; 1.8 keeps both numbers and labels them.

**What the k is worth, measured by arithmetic on this box** (`/tmp/opencode/rrf_k_sim.py`, plain
Python, deterministic seed — a simulation of the fusion formula, not a run of either system). The
crossover is exact: a doc at rank 1 in one arm alone ties a doc at rank r in both arms when **k = r −
2**. Our swept `RRF_K = 1.0` (`terminal/serve/memory.py:112`) is therefore the point where **one arm's
top hit is worth exactly both arms' rank-3**; at k=40 a doc ranked 40 in *both* arms still beats that
solo top-1 (it stops beating it past r≈61), and at k=60 a doc ranked 62 in both arms still wins. On 200 seeded two-lane trials (100 docs, 50 per lane) the top-10 lists at k=1 and k=40 share
**5.43 of 10** items, k=1 and k=60 share **5.34**. So the k is not cosmetic — it moves about half the
injected block — and our swept value says our data rewards a specialist, which is the same conclusion
the llm_multiround authors reached from the other direction: fill by **MAX RRF score across sub-queries,
not sum, "a specialist that is #1 for one sub-query keeps that score"**
(`search/llm_multiround.py:22-25`).

**The reranker, and the measurement that says it can hurt.** Cross-encoder `Qwen/Qwen3-Reranker-4B`,
routed through a named provider: `[rerank] provider` selects the wire protocol — `deepinfra`
(`POST {base_url}/{model}`), `vllm` (`POST {base_url}/rerank`), `dashscope` (native
text-rerank, `gte-rerank-v2`) — and commit `fffbe6ec` (#690) added `provider_ref`, so rerank shares a
`[providers.<name>]` connection (key, headers, named `endpoints` with `api_type`), validated at
startup, printed by `everos config show` with credentials masked (`component/rerank/factory.py:1-24`,
`config/providers.py:15-92`, `default.toml:232-249`). The instruction sent with the query is a
task-shaped sentence, not a default: "Determine if the passage contains specific facts, entities
(names, dates, locations), or details that directly answer the question." (`search/agentic.py:79-85`).
Where the reranker is used (agentic Round 1 → top 10, the skill lane rrf → rerank → top_k,
`skill_hybrid.py:1-10,55-57`), fine. Where it is not: episode HYBRID uses none, and `llm_multiround`
uses none **by measurement** — "the CE was measured net-negative: it scored gold below RRF order and
buried much of it past rank 20" (`llm_multiround.py:18-20`). That is the strongest external support for
our reranker-free fusion in this whole read.

**The two LLM-driven modes, with their published costs.** `agentic` (fixed 2 rounds): recall
(fact-MaxSim dense+sparse → hybrid → **cluster-scoped**, ≤100 members of the owner's clusters) →
cross-encoder rerank 50 → top 10 → one sufficiency call → on insufficient, 3 generated sub-queries →
Round 2 (cap 40) → rerank → top_n (`search/agentic.py:1-26,61-77`; `everalgo/rank/agentic.py:1-20`).
Measured on LoCoMo: median 6.7 s with `gpt-4.1-mini`, of which **EverOS's own work is 0.1 s**, LLM 3.8
s, rerank 1.9 s, embedding 0.8 s, and the second round fires on **12 of 30** searches (20/30 for
`claude-haiku-5.5`, 21/30 for `qwen3-32b`) — `benchmarks/locomo.md:256-271`. `llm_multiround`
(genuinely iterative, ≤3 rounds, per-sub-query RRF blocks, core-first assembly, no CE): **94.29 on both
LoCoMo configs** (`locomo.md:110-118`) — i.e. below `agentic`'s 94.61. The decider is a **pluggable
hook**: prompted LLM in Phase 1, a trained policy in Phase 2, "which makes this loop the RL
environment" (`dto.py:46-49`), and `EVEROS_LLMMR_TRACE_DUMP=<jsonl>` writes one record per round plus
the final injection with per-slot provenance, "so a real Phase-1 run yields the GRPO cold-start
(behavior-cloning) corpus" (`llm_multiround.py:37-41`).

**Against our tiers.** We inject a tier-3 recall block per turn and let the model loop `memory_search`
on its own judgment; they put the loop in the retrieval call and return one list. Their per-sub-query
blocks + core-first fill + `per_subquery_guarantee = 1` (`default.toml:169`) is a concrete answer to a
problem we have measured and not fixed — pilot v2's shape showed the lever working while the mean said
"no effect": the assembly order is the lever, and they guarantee slots per facet. Our
`fusion interleave` + `evidence_budget 600` is the same control surface.

## 6. Config as a per-stage model router

Twelve named LLM tasks (`config/settings.py:264-285`): `boundary, language, episode, summary,
atomic_fact, profile, reflection, agent_case, agent_skill, knowledge, search, decider`. Each
`[llm.<task>]` section takes **any** `[llm]` field for that task only; unset fields inherit from
`[llm]`; `extra` is replaced whole, never merged; an unknown task or field fails startup; env is
`EVEROS_LLM__<TASK>__<FIELD>`; `everos config show` prints what each task resolves to
(`default.toml:115-120`). The twelve are wired one client each — measured: `grep -o "llms\.[a-z_]*"`
over `src/everos` returns exactly those twelve consumers.

Two features make it better than a list of model names.

**(a) Per-task defaults, with the reason attached** (`settings.py:286-330`). `language` overrides
`temperature 0`, `max_tokens 64`, `timeout_seconds 3`, `sdk_max_retries 0`, `invalid_reply_retries 0`
— "the reply is a one-word label … 64 tokens leave no room to think first … the SDK retries are 0 so
the deadline is the whole wait", and a failed call only leaves the language to the episode model.
`decider` overrides `timeout 60`, `sdk_max_retries 0`, `invalid_reply_retries 1` — "four decider
attempts times three SDK requests against a 60 s deadline was a 728 s round". And the docs record the
per-task latency that justifies a section at all: the profile call on `claude-haiku-5.5` with thinking
on runs **28 s median, 41 s p90**, against ~3 s for a flash-lite model, so `[llm.profile]` needs
`timeout_seconds = 240` (`default.toml:134-141`).

**(b) Named providers, referenced, not repeated** (`config/providers.py`). `[providers.<name>]` holds
`api_key`, `headers` (with `Authorization` reserved), and either a `base_url` or a named `endpoints`
table where each endpoint declares its `api_type` — `openai | deepinfra_rerank | vllm_rerank |
dashscope_rerank`. Chat, embeddings and rerank all take `provider_ref` + `endpoint`
(`default.toml` Unreleased notes, commits `fffbe6ec`, `bc271a37`, `642c69f5`), and a config display
exposes only safe connection details.

**Is their shape better than ours? Yes, in the naming and the printout, not in the count.** We have
four aux lanes (title/judge/curate/rerank) in the harness and a per-request `loop_passes` knob, plus
`reasoning_effort` mapped at `frontend.py:182`. We do not have: a name per **memory task** (our clerk is
one lane doing every extraction), per-task temperature/max-tokens/timeout, or one command that prints
what every stage resolves to. **Cost to name a model per memory task in our run config:** cheap for the
printout (a `/memory?op=config` view resolving lane → model → effort → passes, with the source of each
value, the way `run_spec.json` records "each setting's effective value and the section it came from",
`benchmarks/README.md:333-338`); a day for the per-task table, because the clerk's prompts need to be
split by task before they can be routed.

## 7. Lifecycle and ops discipline

Five invariants, each tied to a named test, plus explicit "in review" and "known gaps" columns
(`docs/memory-lifecycle.md:15-128`; `docs/lifecycle_recovery.md` is the operator's runbook, added
`193c495e` #695). The rule that makes the page work: "if an invariant cannot be tied to a test or a
reproducible check, it does not belong here" (`memory-lifecycle.md:11-13`).

- **I1 one message belongs to exactly one memcell** — the session cut writes memcells, `last_memcell_ts`
  and the remaining buffer in **one SQLite transaction**.
- **I2 Markdown is the truth; the index is a projection** — the episode is on disk before `/flush`
  returns; the index may lag; a tombstone is written only for a real deletion, not a watcher race; a
  stale claim cannot overwrite a newer claim's rows; `cascade rebuild` recreates everything.
- **I3 deletion removes the closure, everywhere** — session, by-id, whole-owner and purge each name the
  full set of places a copy lives, including the input log and cluster membership.
- **I4 reads survive a concurrent deletion** — a file that vanishes between `exists()` and the read is
  absent; parsing, permission and schema errors still propagate.
- **I5 the audit log is append-only and deletable** — one JSONL line per validated `/add` in
  `.input_log/YYYY-MM-DD.jsonl`, text verbatim, a base64 attachment over 1 MiB replaced by its length
  and SHA-256, a failed log write never fails the request, 30-day retention.

**The write fence** (`infra/cascade/_fence.py:1-21`) is the answer to a race we have and have not
named: a cascade run reads md, embeds, upserts — with no lock between read and write — so a deletion
landing in that gap gets its rows written back. The deletion adds the row keys to the fence, deletes
them, and the run filters fenced rows before its upsert **and checks again after it**, deleting what a
deletion fenced mid-flight. An entry stays fenced only while a run that started before it is still
going; a restart empties the fence and loses nothing, because the runs in flight ended with the
process. Commit `1406d94c` (#706) is the tail: a cancelled purge confirmation left the in-memory mark
and tombstone raised while the job row was never written, so **the scope stayed closed until restart**
— now the insert is settled and whichever side exists wins.

**Also in the ops column:** a per-memcell delivery state `pending|done|failed` with a bounded startup
resume (30 s total, 5 s per session, `default.toml:281-287`) and a parent guard so a cell whose episode
already exists is not duplicated (commits `fd5f1358` #668, `9d3aa2e6` #703); a SQLite **migration
ledger** with `started_at` before and `applied_at` after, because SQLite keeps an `ALTER TABLE` that ran
before a later failure, so a row started without `applied_at` is the recoverable half-applied state
(`45d5e536` #693); `verify_business_schemas` on names **and Arrow types** at boot (§1); an
online `POST /memory/purge` that clears a scope without stopping the server, with a confirmable nonce
(300 s TTL) and a 7,200 s run budget, and entry-id counters that keep counting so a purged id is never
reused (`docs/storage_layout.md:86-104`, `default.toml:402-413`); a `POST /cascade/quiesce` that drains
before a stop; `cascade status --duplicates`, an opt-in O(N) scan for duplicate `(app_id, project_id,
id)` rows, because LanceDB has no unique constraint and a search silently sees one of two
(`docs/cascade_runbook.md:55-59`); and `/health` carrying a `cascade` block whose `healthy` flag is
flipped by exactly three signals — drain failures ≥3 in a row, optimize failures ≥5, prune stale ≥900 s
— with `reasons` in plain English, and `failed_permanent` deliberately informational
(`docs/cascade_runbook.md:61-96`).

**Against our known bug** (the embedded Postgres stops when the last handle leaves, the curation sweep is
a handle, and the server keeps a stale one — `always.md`): their lesson is that **every long-lived
consumer of a store is a handle with a lifecycle, and it needs a named verdict**. They express it as a
run gate (`gate.py`: per event, `run` or `discard`, and the gate is held around the strategy body) and a
run record with `CRASHED` as a status. Our fix is the same shape: name the handle, give the sweep an
explicit detach, and record the outcome — plus their health discipline: three signals, a plain-text
reason, and counters that read as *unknown* rather than clean when the probe itself failed
(`cascade_runbook.md:90-95`).

## 8. Benchmark integrity — two scores, per-run tables, and an open-loop harness

**Do they ship the audit data?** No, and better: they ship the **pin**. `benchmarks/download_data.sh:33-36`
fetches `dial481/locomo-audit` `errors.json` from a named commit into `benchmarks/data/` (2.8 MB
dataset + 151 KB audit); the data directory is empty in the clone. **99 of the 1,540** LoCoMo questions
have a wrong, ambiguous or unsupported gold answer, each with a corrected one; entries that only fix the
evidence pointer keep their gold and are not re-judged (`benchmarks/README.md:358-362`).

**The convention, and it is worth adopting verbatim** (`benchmarks/README.md:340-356`): every report
prints two accuracies side by side, overall **and per category** — `Accuracy` against the dataset's
gold, for comparing with other systems' published numbers, and `Re-judged` against the audit's
corrected gold, "a question with a wrong gold answer measures the dataset, not the system". Re-judging
changes only the gold: nothing is re-searched or re-answered, the same judge model, the same number of
runs, the same majority vote, written to `rejudge_<method>.jsonl`, resumable; until every disputed
question is re-judged the report prints no re-judged number **and says how many are missing**
(`run.py:2609-2660,2759-2828`). LoCoMo judges every question three times and grades by majority vote.

**Per-run scores are printed, not averaged away** (`locomo.md:183-224`): every run's original /
re-judged pair in a table, the bold marking the run the headline reports, and the **Mean** column beside
it. So 94.61 is visibly the best of 93.70 / 93.70 / 94.61 (mean 94.00), and the run-to-run spread of
about a point is on the page. The significance claim is stated as a method and a result: "a paired
bootstrap over runs and questions, corrected for every pair compared", and **four** differences survive
on the whole page, all ≥2 points (`locomo.md:71-76`). Caveat: **the bootstrap code is not in the repo**
(grep `bootstrap` finds the app bootstrap, not the statistic), so the method is a prose-claim and the
implementation is unconfirmed.

**The metric set, `benchmarks/metrics/ir.py`** (93 lines, dependency-free): over **the list the answer
model actually sees** — assembly order and `top_k` included — at session-level relevance, reporting
`mrr`, `map`, `full_recall_rate`, and `recall@k`, `precision@k`, `ndcg@k` for k ∈ 1,3,5,10,20. Two
corrections are written down and both are load-bearing: the IDCG is built from
`min(len(gold), k)` — every gold item a list of k slots *could* hold, not every gold item the list
happened to return, because a retrieved-relevance IDCG "reports a perfect score for a ranking with half
the answer missing" (ndcg@2 = 1.0 beside recall@2 = 0.5); and a session is credited **once, at its first
occurrence**, so duplicates cannot push nDCG above 1 (`ir.py:12-19`). The module also names the
conflation it fixed: retrieval metrics grade the injected list, `core.py` grades the decider's choice,
"the two answer different questions and were conflated once already".

**The throughput harness, `benchmarks/throughput/`** — the cheapest useful idea in the whole directory.
Stub model providers that replay **14,252 recorded call latencies** from the real embedding endpoint
(median 0.39 s, p95 2.8 s, mean 0.78 s), so "the numbers measure EverOS rather than a provider"
(`throughput.md:268-271`); open-loop load (request *i* goes out at *i*/rate whether or not earlier ones
returned, "so a server that falls behind shows climbing latency instead of quietly lowering the rate");
and a written **kept-up** verdict per step — every request 200, ≥90% of the rate completed while
requests were going out, and the median latency of the last third under twice the first third (or
within 0.5 s) — with rates rising until two steps fall behind (`throughput.md:273-280`). The published
result: on a 4-core, 8 GB server holding 168,821 memories, `hybrid` sustains 14-16 req/s (1.7.1: under
4) and `keyword` 120-140 (1.7.1: 70), and the cause is an index that fits its cache: IVF_FLAT 0.66 GB
re-read ~0.5 GB per query (449 ms, 1.1 GB transient) vs IVF_RQ 24 MB (35-50 ms, 59-130 MB)
(`throughput.md:53-58`). Honest limits section: one machine, one store, search only, one provider's
latency, and a load generator that froze at 160-180 req/s in a first run for a reason they did not find
(`throughput.md:365-384`).

**The pre-flight, `benchmarks/preflight.py`** (226 lines): "checks that stop a run before it spends
anything … Every problem is collected before any is reported, so a first run is told everything it is
missing at once instead of one item per attempt", with the required capabilities derived from the chosen
retrieval method — the same rule the server enforces (`SearchManager._validate_components`) — plus a
one-shot probe of the decider before the first question (`decider_probe.py`)
(`preflight.py:1-16`). And the store-reuse trick: a run's stores serve any retrieval method without
re-ingesting — `STAGES="search answer judge" --everos-root <store>` with a new `RUN`, and the earlier
search/answer/judge files archived as `*.superseded.jsonl` (`benchmarks/README.md:283-298`).

## 9. Tests, verification, use-cases, instrumentation

**Test strategy** (`Makefile:124-166`, `.github/workflows/ci.yml`): `test` = `pytest tests/unit`,
`integration` = `tests/integration`, `acceptance` = a marked subset in two groups, `cov` = unit +
integration with `--cov-fail-under=80`. 531 test files, 4,199 test functions (measured). CI matrix:
lint, unit on ubuntu + **Windows** + Python 3.13, integration on ubuntu + 3.13, package. Everything runs
without a GPU: providers are faked (`tests/fakes/llm.py`, `llm_scripts/`, `embedding.py`, `indexes.py`,
`stores.py`), and LanceDB and SQLite are in-process. A differential suite against an external checkout
skips when absent — 269 of 395 benchmark tests — "and `make test` still reported success" (`Makefile:127-132`, target `verify-parity`).
The lint column is a set of repo gates, each its own make target: `docs-check`, `check-commits`,
`check-pr-title`, `check-assets`, `check-file-sizes`, `check-deprecated-names`,
`check-github-contributor-docs`, `check-cjk`, `check-datetime`, `check-singletons`, `check-openapi`
(OpenAPI drift against the routes), plus import-linter contracts named in `pyproject.toml:277-292`
("Layered architecture", "entrypoints-forbidden: entry points import the service, not what it wires").
`tests/_consistency_assertions.py` holds cross-store assertions.

**`verification/` is TLA+.** Three models of the memcell delivery protocol — `MemcellDelivery.tla`,
`MemcellLock.tla`, `MemcellOwnership.tla` — with nine `.cfg` model-checking configs named for the
property each checks (`NoDuplicate`, `NoPartialFail`, `OwnSubset`, `LockYes`, `LockNo`,
`NoDeleteRace`, `Clean`, `AgentOnly`, `AsBuilt`) and a `run.sh` (`verification/memcell-delivery/`,
added `8965a6fb` #702). The convention: one model, one property per config, and the **as-built** config
recorded beside the ideal ones.

**Use-cases and examples**: `use-cases/` = 90 files in three demos (the Claude Code plugin is legacy
cloud — `use-cases/claude-code-plugin/README.md:9-14` says so — plus a game-of-thrones demo and
`openher`); `examples/` = `langfuse/` and `memtrace/` (export PNG, inject QA results, merge, attribute).

**MemTrace is the funnel we don't have.** An optional extra (`pip install 'everos[memtrace]'`,
`EVEROS_MEMTRACE_ENABLED=1`) that records an execution graph per request: `/add` records input messages,
buffer changes, boundary results, memcells, extraction results and persisted memories; `/search` records
the query, **the candidate pools** (up to 50 each, with `total_count` and `truncated`), the hits, the
**assembled context**, and the unprocessed messages; failed requests record their stages
(`docs/memtrace-instrumentation.md:84-105`). Background writer, full reconcile at startup / every 30 s /
at shutdown, one tracing server per export directory, deletion and purge discard the affected graph files
(`memtrace-instrumentation.md:123-135`).

Compare to our provenance pair: `turns.injected` records what a turn was given, and
`memory_search(cites:[ids])` grades a citation against it and answers `fact:<id>:<sha8>`. Ours is
**query-time and cheap** — a row per turn, joinable, and it grades. MemTrace is **per-stage and wide** —
it shows where a candidate dropped out of the funnel, which is the diagnostic we reach for by hand.
A port does not need smartcomment: add `stage`, `pool_size`, `returned` and `kept` to the
`lme_retrieval_ab.py` output and one JSONL per question, and the arm gains the funnel for free.

**`docs/github-sync.md`** (correcting the brief): it is not "git as a memory surface". It is the
internal-GitLab → public-GitHub mirror rulebook, and the shape is what's good — five numbered tables:
*Must Delete on GitHub* (with the reason and what replaced it), *Must Preserve (do NOT overwrite)*,
*Overwrite from GitLab*, *Do NOT sync to GitHub*, *Do NOT sync to GitLab*, then the exact `rsync -a
--delete --exclude …` command and a pre-PR checklist (`docs/github-sync.md:14-156`). That is precisely
the document our vault lacks: a per-path statement of who owns each file and which way it flows
(store→vault for projected facts, human→store for hand-written notes, manifest-owned for the concept
and code notes).

---

## What to take, ranked

Ranked by payoff per unit of cost, each with the instrument that prices it. "cheap" = an afternoon on
one file; "day" = a migration plus code; "needs-a-daemon" = more than one Postgres.

| # | take it | from (code path) | touches in Strata | cost | how we measure it |
|---|---|---|---|---|---|
| 1 | **Child-lane MaxSim + LR-calibrated fusion**: ANN over the child rows (facts, chunk sentences), max-pool the child's cosine onto the parent, fuse the lanes, then score with a **fitted** logistic regression on `(cosine, bm25)` → a `[0,1]` score a `min_score` floor can use | `recall/maxsim.py:26-85`, `search/hierarchy.py:6-15,73,105-122`, `everalgo/rank/fusion.py:46-60,94-108`, `everalgo/rank/weight.py:74-80` | `terminal/serve/memory.py` fusion (the `RRF_K = 1.0` line, 112), the doc-chunk → document/paper parent link, a new `min_score` on `memory_search` | **cheap** (the LR is a logit; fit coefficients with sklearn-free gradient descent on the panel) | `lme_retrieval_ab.py --offline` (~45 s, mechanism): report MRR / MAP / recall@k / nDCG@k for RRF k∈{1,40,60} × fusion∈{rank, LR}, ≥3 repeats, then the LME venue (~80 min) for the winner |
| 2 | **Two scores per run + the IR metric set**: print `Accuracy` and `Re-judged` per category; grade retrieval over **the list the answer model saw**, session-level, with the fixed IDCG (`ideal = min(len(gold), k)`) and first-occurrence gains | `benchmarks/README.md:340-366`, `run.py:2609-2660,2759-2828`, `benchmarks/metrics/ir.py:1-93` | `terminal/tools/lme_harness.py`, `lme_retrieval_ab.py`, `bench/p1/` | **cheap** | it *is* the instrument; adopt on the next 3-repeat panel and diff the two scores per question type |
| 3 | **The case → cluster → skill growth loop**: a `CASE` row per substantive trajectory `{task_intent, approach, key_insight, quality_score, parent}`, the kNN graph as the cluster trigger, one merge call per cluster with the **coverage ≥ 60% → update, else add** rule and the confidence anchors, writing a real `SKILL.md` the harness loads | `models.py:239-249,400-415`, `strategies/extract_agent_case.py:66-120,174-194`, `strategies/extract_agent_skill.py:100-118,251-358`, `everalgo/agent_memory/prompts/skill_success.py:81-110`, `prompts/case_compress.py:29-90`, `prompts/case_filter.py:23-59` | a new shelf + the clerk (one sub-call), `~/Projects/opencode-custom/skills/` (24 skills grow from experience), the graph pass (kNN, 0.423 s, 0 tokens) as the clustering arm | **day** (rows + clerk sub-call + one merge prompt); the skill *file* format is already ours | skill-utility probe: same task, skill injected vs not, ≥3 repeats, score on completion; and a retrieval-only arm for **selection** — does the grown skill beat the hand-written one at the same task |
| 4 | **Entry-keyed projection with a content digest of only the content-bearing fields**: notes named `{id}.md` (id only), a `vault_state(path, entry_id, content_sha256, mtime, status, retry_count, lsn)` table, an inotify watcher + queue + per-entry diff, `FOR UPDATE SKIP LOCKED` as the claim | `docs/storage_layout.md:214-240`, `_projections/_daily_log_base.py:11-16,117-168,170-185`, `cascade/reconciler.py:70-152`, `sqlite/_tables/md_change_state.py:82-85` | `terminal/tools/m10_vault.py` (the name scheme, the manifest, `--pull`), plus a `--watch` mode | **day** | measure the edit path both ways: seconds from an Obsidian save to the edited text being retrievable, and files-written per day (today: an 8.78 s full pass, 7,268 owned files, 0.20 s lint) |
| 5 | **The background-run ledger + the stale-event gate**: one row per run `{strategy, status, attempt, started, finished, error, event_payload, max_retries_snapshot}` with `RUNNING → SUCCESS \| FAILED \| DEAD_LETTER \| CRASHED`, payload kept on failure and emptied on success, and a per-event `run`/`discard` verdict so a purge retires queued work | `infra/ome/records.py:21-60`, `infra/ome/gate.py:1-30`, `docs/how-memory-works.md:228-276` | the curate clerk (its 30-min tick, `--batches 2`, the 240 s silence gate), the `terminal/tools/state/` logs → a table | **day** | clerk observability: pending-age p50/p95 and said→written median (today 6.92 h), dead-letter count per week, runs-per-tick — all from the ledger, no new bench |
| 6 | **Per-task model router + a resolved-config printout**: name every LLM task, per-task `temperature` / `max_tokens` / `timeout_seconds` / retries as *defaults of the task*, and one command that prints each stage's effective model and the section it came from | `config/settings.py:264-330`, `config/default.toml:115-151`, `providers.py:15-92`; the printout convention `benchmarks/README.md:333-338` | the run config's lanes, `opencode.jsonc`'s `model#variant` picks, the `loop_passes` knob | **cheap** for the printout; **day** for per-task routing (the clerk's prompt must be split first) | output tokens + wall time per task (we have 273 output tokens/fact on the graph pass), then the LME venue with the cheap model on the lanes a flash can carry, ≥3 repeats |
| 7 | **Ordered deprecation for merges**: a `merge` verb that deprecates the parents **only after** the child's derived rows exist, and a `deprecated_by` pointer on the row so a query filters the retired set | `docs/reflection.md:112-135`, `reflection/orchestrator.py:1-27`, `strategies/finish_reflection.py`, `_daily_log_base.py:298-373` (#701 batching) | `correct` / `invalidate`; a `merge` op on `/memory`; the retrieval's `stale_demote 0.15` path | **day** | LME temporal types (`_abs` included), ≥3 repeats, and a false-merge count — the merge laws exist because LLM consolidation false-merged at 44% and 39%, so the number to beat is those |
| 8 | **The prompt-shape discipline**: rules → caller's custom instructions → data, ordered by how often each part changes, so a prompt-cache prefix is as long as possible; and a hard word cap on the reasoning field | `everalgo/boundary/prompts/en/chat.py:43-46` (the layout), `:24-32` (the 25-word cap: median **299** output tokens per batch call for `qwen3-4b-instruct-2507`, 108 for `gpt-4.1-mini`, uncapped), `prompts/skill_success.py:1-20` | the clerk's prompts, the tier-2 cartridge (which is this discipline already), the judge lane | **cheap** | decode tokens per clerk call (the graph pass's 273/fact is the baseline), and the tier-2 reuse rate after reordering |
| 9 | **A health block with a plain-text reason and exactly three signals**, and counters that read as *unknown* when the probe itself failed | `docs/cascade_runbook.md:61-96` | `/health`, `/metrics` | **cheap** | the box's own week: how often each signal fires; the embedded-Postgres-stops bug is the first candidate (a `store_handle` signal: handles open, postmaster alive) |
| 10 | **The pre-flight + the store-reuse convention**: collect every missing thing before spending, probe the LLM lanes once, and score a stored panel's retrieval methods against already-built data with a new `RUN` and `*.superseded.jsonl` archives | `benchmarks/preflight.py:1-16`, `benchmarks/README.md:283-298` | `lme_harness.py`, `lme_retrieval_ab.py` | **cheap** | time-to-first-result on a cold panel start, and the count of panel runs that died at minute 40 for a reason a 30-second probe would have caught |
| 11 | **Open-loop load with a written kept-up verdict, replayed from recorded model latencies** | `benchmarks/throughput.md:268-296`, `throughput/load.py`, `stub_models.py` | a `/v1/completions` load harness against 127.0.0.1:8005, latencies drawn from the engine's own request log | **day** | sustained requests/s at p50/p95 for the browse-pilot tiers; one variable per boot |
| 12 | **The admission gate as a probability with a size bypass**: judge P(work completed correctly), admit ≥0.70, skip the judge above 50k input tokens, and carry the decision as provenance on the row | `everalgo/agent_memory/gate.py:59-146` | the judge lane; a `gate` jsonb on case rows | **cheap** | second-round rate and admit rate per day, against our own `loop_passes` choice on the same turns |
| 13 | **The cluster-scoped agentic scope**: bound Round 1 to the owner's clusters (base hits first, then the members closest to the query, ≤100), so the rerank pool is bounded no matter how big the store | `search/agentic.py:1-26,65-77` | the browsed arm | **day** (a `cluster` column + one vector kNN) | `lme_retrieval_ab.py --offline` with a cluster-scoped candidate set vs the full scan, 3 repeats |
| 14 | LanceDB maintenance cadences (optimize 60 s, prune 300 s / 60 s retention, 12 h index rebuild, index-cache sizing) | `_worker/_tuning.py:39-67,215-277` | nothing — Postgres `VACUUM` + an HNSW index do this | **cheap** (do nothing) | — |

## What not to take

1. **Three stores for one memory.** md + SQLite + LanceDB is two derived copies of a set we keep in
   one table. Take the **digest diff** (#4 above), not the stack. Their own cost is real: a documented
   read-your-write gap (sub-second typical, 10-15 s under load, `how-memory-works.md:299-311`) plus a
   pinned-version quirk where a row written in the last optimize interval is missing from BM25 when the
   term repeats in it (`how-memory-works.md:171-177`), plus `cascade status --duplicates` because the
   index has no unique constraint (`cascade_runbook.md:55-59`).
2. **Skill retirement by LLM score.** `retire_confidence = 0.1` is an ordinary skill carrying a low
   number; the retire branch is unimplemented by decision (`extract_agent_skill.py:51-64`). Take the
   confidence **arithmetic**, keep our hand-pruned skill set, and make retirement a human edit to a file
   the loader already reads.
3. **Foresight as a row type.** Ten dated predictions per episode, and 1.7.1 deleted the lane: "off by
   default since 1.2.3; **no route ever returned its output**" (`CHANGELOG.md:617-624`). This is
   `evermemos.md`'s take-5 — downgrade it, and note the pattern: a lane costs its extraction calls plus
   a storage kind, and the cheapest way to be sure it pays is to put it in the served response first.
4. **Nested RRF that throws away the inner scores.** `rrf(rrf(sparse, dense), fact_lane)` re-ranks L1
   by position, so in the nested L3 fusion at k=60 the top entry beats the second by **0.00053**
   (0.032787 vs 0.032258, computed in `/tmp/opencode/rrf_k_sim.py`) and the fact lane's own magnitude is
   invisible. One fusion
   over three arms, with weights, is the simpler object.
5. **`top_k = -1` (unlimited, capped 100) as the default** (`dto.py:99`) — a request that does not
   state its budget gets one decided for it. Our `evidence_budget 600` is stated.
6. **Deprecation as a growing frontmatter map on a day file** (`docs/reflection.md:181-191`) — fine for
   them (a per-survivor batched update, #701), but our `deprecated_by` column is one value per row and
   needs no rebuild of a file's frontmatter.
7. **The tokenizer's CJK work** (`081aad51` Hangul bigrams, `c88143db` kana bigrams, the rebuild
   consequence in `CHANGELOG.md:65-100`) — real engineering, no bearing on this box.
8. **`extra` replaced whole, never merged**, in the per-task LLM config (`default.toml:115-117`) — a
   footgun worth naming in our own lane config rather than copying.

## Where we are clearly ahead

1. **One store, no index-lag window.** Our write is the read's target: `remember` / `correct` land in
   the same Postgres both retrieval arms read. EverOS's read is eventually consistent with its truth by
   design, with a documented 10-15 s tail under load and a pinned-version BM25 visibility bug
   (`how-memory-works.md:171-177, 299-311`). We pay for it in a different place — the 8.78 s vault pass
   — and that cost is on the projection, not on the answer.
2. **A read surface a model can navigate unaided.** Six verbs on one endpoint — `q`, `class` (a drawer
   newest-first), `catalog` (the map of 143 shelves), `cites` (grades a citation against
   `turns.injected`, answers `fact:<id>:<sha8>`), `page`, `code` (a file path joined to the repo graph)
   — and one call fuses facts with 33,475 document chunks. EverOS's `/search` takes **`user_id` XOR
   `agent_id`** (`dto.py:74-87`, `manager.py:3-7`), so a question that wants the user's episodes *and*
   the agent's skills is two calls, and `atomic_fact` is not a `/get` type at all — facts reach the
   prompt only attached to an episode, at most one per episode
   (`CHANGELOG.md:493-494`, `docs/api.md:584-596`).
3. **Prefill economics.** A tier-2 standing cartridge reusing ~75,000 of 75,354 prompt tokens (measured
   2026-12-01) is a cost structure a per-call pipeline has no analogue for; their own breakdown says
   0.1 s of a 6.7 s `agentic` search is the memory system and 6.5 s is models
   (`locomo.md:261-271`), and their write path is 2 LLM calls on the request plus a background chain.
4. **A scar that is queryable and a correction that is one step.** `correct` supersedes exactly one
   parent and inherits its shelf; `purge` writes sha256 + a 200-char head to the `purges` ledger (3,092
   rows) before the row goes; `cites` grades what was claimed against what was injected. Their profile
   is a single file rewritten whole (the version chain is one row deep in the Mongo-era path), and
   Reflection has "no one-click rollback yet" (`docs/reflection.md:328`).
5. **Deterministic where LLM judgment was measured to be wrong.** Our merge laws are measurements
   (false-merge at 44% and 39%); `RRF_K = 1.0` is swept on 10,973 rows × 500 questions. EverOS's k is
   60 because it is `everalgo`'s default and 40 for benchmark parity (`hierarchy.py:73`,
   `agentic.py:64`), frozen as module constants with no knob at the fusion layer
   (`agentic.py:11-13`).

## Open questions to take to the owner

1. **Note naming: id-only, or id + slug?** Moving to `{id}.md` (EverOS's entry-keyed shape) makes a
   text edit an in-place update of one note, kills the rename churn, and makes a per-entry digest
   projection natural. It costs the filename's readability in Obsidian, which is the vault's whole
   point for a human reader. Compromise: `{id}.md` with the slug as the H1. Decide, then measure the
   edit-to-retrievable path both ways (take-4).
2. **Do we want an agent-skill track, and who prunes it?** 24 hand-written skills, descriptions riding
   every request. A growth loop (take-3) adds a skill per problem class the cases cluster into;
   EverOS's own answer to retirement is "deferred, a design decision" (§3). If we grow skills we need a
   retirement rule that is not an LLM score.
3. **LR fusion: fit it, and on what labels?** Their coefficients (6.2747 · cos + 0.09395 · bm25 − 4.858)
   are for their embedding model and their BM25. Fitting ours needs a per-row relevance label on the
   LME panel — we have gold sessions per question, not gold rows. Is session-level gold good enough to
   fit a row-level LR, and does the fitted calibration beat rank fusion on the retrieval-only arm?
   (take-1 prices it in ~45 s.)
4. **What is the funnel we cannot see today?** MemTrace's value is the candidate-pool record
   (`memtrace-instrumentation.md:84-105`). Do we add `pool_size` / `returned` / `kept` per arm to the
   retrieval-only arm (cheap, offline), or per-turn trace rows to Postgres (heavier, online)?
5. **Which of our tasks deserve a model name?** Our clerk does boundary-free harvesting, fact
   extraction, shelf choice and linking in one lane. Splitting it into named tasks (take-6) is a
   prerequisite for routing the cheap ones to a flash model with a 3-second deadline, the way
   `[llm.language]` is. What is the current per-task output-token count, and is the split worth a day?
6. **Do we adopt "two scores per run" and go audit LongMemEval's gold?** LoCoMo has a third-party audit
   of 99/1,540 (6.4%). LongMemEval's 500 questions have no audit file in this repo. If ours has a
   comparable rate, our 0.761 is partly a measurement of the dataset. A 20-question hand audit is a
   weekend and it changes what the panel means.
