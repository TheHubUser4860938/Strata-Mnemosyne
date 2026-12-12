# EverMemOS (EverMind-AI, now **EverOS**) — the four-database conversation memory, read in code

**Clone:** `https://github.com/lipps/EverMemOS` @ `60e6a6e` (branch `main`, HEAD dated **2025-11-17**,
8 commits: `Initial commit` 2025-10-31 → `Replace codebase with memsys-opensource` 2025-11-11 →
`Transfer code from memsys-opensource to EverMemOS` 2025-11-16 → three docs commits), 41 MB, read
locally at `/tmp/opencode/research/EverMemOS`. `src/` = **332 .py files, 66,299 lines** (measured:
`find src -name '*.py' | wc -l`, `… -exec cat {} + | wc -l`).
**License:** Apache-2.0 (`LICENSE`, `NOTICE` "Copyright 2025 EverMem AI"); migrated from MIT on
**2025-10-28** (`LICENSE_CHANGE_SUMMARY.md:6-9`).
**Stars / age:** the parent is now **`EverMind-AI/EverOS`** — **14,084 stars, 997 forks, 52 open
issues**, created **2025-10-28**, pushed the day of this read (fetched 2026-12-10 via the `github`
MCP, `search_repositories owner:EverMind-AI`; 12 commits dated 2026-12-10, `HEAD 15e2cece`).
Releases `v1.0.0` 2026-06-06 → **`v1.8.0` 2026-11-25** (27 releases, `list_releases`; every release
is named **EverOS**, not EverMemOS). No funding round is stated in the repo; the org publishes an
ecosystem (`EverAlgo` 34★, `MSA` 3,522★, `EverMemBench` 26★, `Raven` 6,471★, `HyperMem` 26★).

**What the fork changes: nothing in the code.** All 8 commits are authored by one person
(`huchuanrui`), the two big ones are bulk code imports from an internal repo named
`memsys-opensource`, and `.gitlab/CODEOWNERS` names three internal owners
(`@chandler.zhang`, `@libin.zhang001`, `@yeanhua`) — the code lives on a private GitLab. The last
three commits touch only `README.md`/`README_zh.md` (website badge, a Nemori acknowledgment). So
this clone is the **v1.0.0-era snapshot of the parent**, and the parent has moved on.

**The parent has moved, and it moved toward us.** Today's EverOS README (fetched 2026-12-10,
https://raw.githubusercontent.com/EverMind-AI/EverOS/main/README.md) sells "**Markdown + SQLite +
LanceDB; no MongoDB, Elasticsearch, or Redis required**", a canonical `.md` source of truth that is
"readable, editable, diffable, and Git-versioned", orthogonal retrieval on
`user_id / agent_id / app_id / project_id / session_id`, and background **reflection** that merges
episode clusters and rewrites profiles and skills between sessions.
Read this file as the **four-database generation** of a project that has since cut its daemon count.

**The parent's published table, read in full (fetched 2026-12-10,
https://raw.githubusercontent.com/EverMind-AI/EverOS/main/benchmarks/locomo.md).** LoCoMo, 1,540
questions, answer model `openai/gpt-4.1-mini`, judge `openai/gpt-4o-mini` ×3, re-judged against the
99 questions the LoCoMo audit disputes. Four retrieval methods, and the spread between them is the
most useful external evidence this file carries for our **"no LLM call in the interactive hot path"**
filter:

| method | LLM at query time | median search | `gpt-4.1-mini` score | best of any column |
|---|---|---|---|---|
| `agentic` | yes (sufficiency judge + query writer + rerank) | 6.7 s | 94.61 | 95.78 |
| `hybrid` | no | **0.27 s** | 93.64 | 94.94 |
| `vector` | no | 0.25 s | 92.73 | 94.22 |
| `keyword` (BM25) | no | **0.01 s** | 91.04 | 92.86 |

So on their own data, the LLM round in retrieval buys **+0.97 points for 25× the latency**
(93.64 → 94.61 at 0.27 s → 6.7 s), and their page says the run-to-run spread is about one point:
the headline `agentic` 94.61 is the **best of three runs**, whose mean is 93.03 original / 94.00
re-judged. Only four differences on the whole page survive their paired bootstrap, all ≥2 points.
Second-round rate: **12 of 30** searches on the published config (15-21 of 30 on the others), and
EverOS's own non-model work in an `agentic` search is **0.1 s** of the 6.7 s — 3.8 s LLM, 1.9 s
rerank, 0.8 s embedding. Write side: `add` returns after boundary + episode (median 0.9-2.3 s),
summary and atomic facts follow in the background, all-extraction-done 10-46 s. LongMemEval:
**94.00%** on the same 500 questions we panel.

---

**Comparative question for this file (as briefed):** EverMemOS is a conversation-first,
four-database, LLM-extraction memory system; Strata is a Postgres-native, shelf-classified,
turn+fact store with a document corpus beside it. What does EverMemOS do that we have no mechanism
for, and which of those mechanisms port to Postgres without buying three more daemons?

**The short answer, up front (§1, §5, §7): the load-bearing mechanism is the boundary decision, not
the four databases.** One LLM call per add answers "does the current episode end here?"
(`src/memory_layer/memcell_extractor/conv_memcell_extractor.py:228-289`), and that single verdict
converts an undifferentiated message stream into a few hundred **MemCells** — narrative units with
a timestamp, a participants list and the verbatim messages inside. Every other memory type is
derived downstream of it (episode per participant → event_log facts → 10 foresight predictions →
cluster → profile), so the whole system inherits one good segmentation. The four stores are an
implementation of that one idea at scale, and the parent has already proved the idea survives on
two stores. **What is portable to Strata, in order:** (1) the **evidence pointer** — the profile
prompt is fed a transcript whose lines carry `[conversation_id:…]`, and every claim's `evidences`
are validated against the ids that actually exist, with no-evidence claims pruned
(`…/profile_memory/conversation.py:167-174`, `…/value_helpers.py:223-230`,
`…/evidence_utils.py:258-301`); (2) the **automatable insufficiency judge** — rerank 20 → 5, ask one
temp-0 JSON question, run a second round only on "insufficient"
(`src/agentic_layer/agentic_utils.py:21-43,273-340`), which the parent measures as firing on
**12-21 of 30 searches** (fetched 2026-12-10, locomo.md, search-latency appendix); (3) the
**two-layer eval checkpoint** (`evaluation/src/utils/checkpoint.py:31-35,175-186`), where the output
file *is* the checkpoint; (4) the **online cluster object** as a write trigger — centroid + count +
last timestamp per topic (`src/memory_layer/cluster_manager/manager.py:94-107`). What is *not*
portable: the daemons themselves — MongoDB, Elasticsearch, Milvus and Redis are each a thin
convenience over documents we can express as JSONB, tsvector and pgvector (§6).

---

## 1. The MemCell, and how a conversation boundary is decided

The atomic unit is a **MemCell** = one closed episode of conversation. Schema, verbatim
(`src/memory_layer/types.py:63-93`):

```
event_id: str                 user_id_list: List[str]
original_data: List[Dict]     timestamp: datetime
summary: str
group_id, participants, type, keywords, subject, episode   (all Optional)
semantic_memories: List[SemanticMemoryItem]   event_log: Any   extend: Dict
```

Required on construction: `event_id`, `original_data`, `summary` (`types.py:95-102`). The stored
shape is a Mongo document `memcells` with `timestamp` as the **shard key** and composite indexes
`(user_id, timestamp↓)`, `(group_id, timestamp↓)`, `(participants)`, `(user_id, type, timestamp↓)`
(`src/infra_layer/adapters/out/persistence/document/memory/memcell.py:67-183`).

**How the boundary is decided: an LLM, once per memorize call.** Not per message, not a
heuristic, not a topic-segmentation model. `_detect_boundary` formats the buffered history and the
new messages *with timestamps*, adds a prose time-gap line, and asks
`CONV_BOUNDARY_DETECTION_PROMPT` for a verdict (`conv_memcell_extractor.py:241-257`). The contract
(`src/memory_layer/prompts/en/conv_prompts.py:55-61`):

```json
{ "reasoning": "One sentence summary of your reasoning process",
  "should_end": true/false, "should_wait": true/false,
  "confidence": 0.0-1.0,
  "topic_summary": "If should_end = true, summarize the core meaningful topic …" }
```

The prompt is a real segmentation policy, not a vibe: five ranked signals with **substantive topic
change highest priority**; explicit special rules ("Greetings + Topic … should be ONE episode",
"'By the way' … usually continue the same episode", closures "stay with the current episode");
and a length target — "**Aim for episodes with 3-20 meaningful exchanges**"
(`conv_prompts.py:39-52`). `confidence` is parsed and carried (`BoundaryDetectionResult`,
`conv_memcell_extractor.py:44-51`) and **never used** — nothing reads it. `should_wait` is the
third answer: "insufficient information to make a confident boundary decision"
(`conv_prompts.py:53`) → the messages stay buffered and are re-offered next time
(`base_memcell_extractor.py:266-271`, `conv_memcell_extractor.py:471-473`).

**The buffer is Redis, and it is the whole state machine.** `/api/v3/agentic/memorize` `LPUSH`es the
message to `chat_history:{group_id}` and sets a **24 h TTL**
(`src/infra_layer/adapters/input/api/v3/agentic_v3_controller.py:189-194`); the pipeline reads the
whole list back (`src/biz_layer/mem_memorize.py:321-352`); on a boundary it **deletes the key** and
starts a fresh episode (`mem_memorize.py:790-798`). Consequence read in code, not measured:
`LPUSH` + `lrange(0, -1)` returns **newest-first**, so the transcript the boundary judge reads is in
reverse chronological order (`conv_memcell_extractor.py:126-164`), and `_calculate_time_gap` compares
`conversation_history[-1]` — the **oldest buffered message** — against the new one
(`conv_memcell_extractor.py:176-179`). The time-gap hint is therefore "gap since the episode
started", not "gap since the last message", and the label it prints (`"Time gap: {hours} hours
(same day, but significant pause)"`, `:219-220`) says the latter. **Unconfirmed static analysis** — I did not
run it.

**Cost, and is it cheap enough per-request?** Counted from the code path for one 1:1 assistant
boundary (`mem_memorize.py:683-908` + `src/memory_layer/memory_manager.py:112-181`):

| step | calls | where |
|---|---|---|
| boundary detection | 1 (up to 5 tries, no backoff) | `conv_memcell_extractor.py:258-289` |
| group episode (writes `MemCell.episode`) | 1, retried ≤5 with 0.5 s sleep | `conv_memcell_extractor.py:380-447` |
| event_log on the MemCell | 1 | `memory_manager.py:160-172` |
| personal episode **per participant** | P, concurrent | `episode_memory_extractor.py:436-510` |
| semantic foresight per personal episode | P (+ 10 embeddings) | `semantic_memory_extractor.py:156,275-288` |
| event_log per personal episode | P | `memory_manager.py:252-265` |
| clustering | 1 embedding | `cluster_manager/manager.py:283` |
| profile value gate + profile extraction | 1 + (1 per user, assistant) or 2 + 1 (group) | `profile_manager/manager.py:176-224`, `profile_memory/extractor.py:257-258,386-394` |

≈ **9 LLM calls per boundary** for P=1, plus ~13 embedding calls. The parent measured the same
shape: boundary call median **1.3 s** (`gpt-4.1-mini`), episode 3.1 s, summary 1.4 s, atomic facts
3.8 s; an add of one message under **step** detection = one boundary call ≈ 1.3 s, and a whole
LoCoMo run costs **~5,250 boundary calls / 17-22 min** of ingest with 10 servers versus **544 calls
/ ~4 min** under **batch** detection (one call per add), yielding ~550 episodes vs ~320 (fetched
2026-12-10, locomo.md, write-latency sections). **Verdict: yes, per-request is affordable** — the
parent ships both, and step detection bought **+0.26 points** (94.61 vs 94.35), inside the
run-to-run spread of about one point.

**Against our turn/fact split.** Our clerk harvests from turns on a 30-min timer gated on 240 s of
engine silence, median **said→written 6.92 h** (box measurement, `always.md`). EverMemOS's latency
unit is the **episode**, not the fact: the user sees the MemCell land within seconds of the boundary,
and the expensive derived views (semantic, profile) follow. The mechanism we do **not** have is
*segmentation*: our turns are whatever the client sent, and our facts inherit that grain. Their 3-20
exchange target is a decision about retrieval granularity, made once, in prose, in a prompt.

## 2. Memory types and their schemas

`MemoryType` lists nine (`src/memory_layer/types.py:8-21`): `episode_summary`, `baseMemory`,
`profile`, `preferences`, `relationships`, `semantic`, `event_log`, `group_profile`, `core`.
Shipped as Mongo collections, with the LLM cost marked:

| type | collection | row holds | LLM-generated? |
|---|---|---|---|
| **MemCell** | `memcells` | `summary` + verbatim `original_data` + `timestamp` + `participants`; carries `episode`/`event_log` inline | boundary 1× + episode 1× |
| **episode** | `episodic_memories` | `user_id, group_id, timestamp, participants, summary, subject, episode, type, keywords, linked_entities, memcell_event_id_list, extend, vector, vector_model` (`document/memory/episodic_memory.py:19-41`) | yes — one per participant, `title/summary/content` from the prompt (`prompts/en/episode_mem_prompts.py:18-22`) |
| **event_log** | `personal_event_logs` | `user_id, atomic_fact (one sentence), parent_episode_id, timestamp, group_id, participants, vector` (`personal_event_log.py:26-43`) | yes — one call per episode returning `{"time": …, "atomic_fact": [ … ]}` (`event_log_extractor.py:29-42`) |
| **semantic_memory** | `personal_semantic_memories` | `user_id, content, parent_episode_id, start_time, end_time, duration_days, evidence, vector` (`personal_semantic_memory.py:26-45`) | yes — **exactly 10 predictions per episode** (`semantic_memory_extractor.py:110-116`) |
| **profile** | `user_profiles` (cluster path) / `core_memories` (group path) | one document per `(user_id, group_id)` with ~17 named slots + `version` + `cluster_ids` + `memcell_count` (`user_profile.py:17-42`) | yes — 1-3 calls per cluster batch |
| **group_profile** | `group_profiles` | `topics: [TopicInfo]`, `roles: {role: [RoleAssignment]}`, `subject`, `summary`, `version`, `is_latest` (`group_profile.py:67-107`) | yes — not reachable from `/api/v3/memorize` (see below) |
| **relationship** | `relationships` | `source_entity_id, target_entity_id, relationship: [{type, content, detail}]`, unique both directions (`relationship.py:17-71`) | **no extractor** — read-only in v1 (only consumer is `fetch_mem_service.py:173`) |
| **entity / behavior_history** | `entities`, `behavior_history` | documents + repositories, read-only | no extractor |

The **prompt contracts** are the real content. Episode (`prompts/en/episode_mem_prompts.py:18-22`):
`title` "10-20 words", `summary` "50-100 words", `content` = "A detailed factual record … in
third-person narrative … what happened, when it happened, who was involved, what decisions were
made, what emotions were expressed, and what plans or outcomes were formed", with two retrieval-aware
rules: "use the dual format: **relative time (absolute date)**" and "**Use specific names
consistently rather than pronouns** to avoid ambiguity in retrieval" (`:32-34`). Event log
(`prompts/en/event_log_prompts.py:36-47`): one idea per `atomic_fact`, "independent and retrievable
on its own", preserve explicit dates verbatim, **resolve relative times against the episode time and
append the resolved date in parentheses** — the example output is literally
`"Gina said that she had launched an ad campaign for her clothing store yesterday (March 9, 2024)."`
(`:96`).

**Which are worth adding to a store that has facts, turns and document chunks?** Three, ranked.
(1) **event_log** — it is our `fact` lane, and their contract (one idea per row, resolved date
inlined in the text) is a better-written prompt than our clerk's, at a cost we already pay.
(2) **episode** — a mid-grain row between our turn (too small to answer "what did we decide about
X") and our fact (too thin to narrate); one `kind='episode'` lane with `participants[]` and a
`seq` range over turns. (3) **semantic foresight** — 10 dated predictions per event is a genuinely
new row type for us (see §4). Skip `relationship`/`entity` (they are unread in v1) and skip
`group_profile` unless we go multi-speaker.

## 3. The profile as a living object — the closest thing to `USR/PREF`

This is the deepest divergence, and the one to learn from. **Their profile is one object with
named slots; ours is one row per claim with supersession.**

**The slot taxonomy, verbatim** (`src/memory_layer/memory_extractor/profile_memory/types.py:54-81`,
mirrored in the `core_memories` document at `document/memory/core_memory.py:28-99`):

```
user_name, hard_skills, soft_skills, output_reasoning,
way_of_decision_making, personality, projects_participated, user_goal,
work_responsibility, working_habit_preference, interests, tendency,
motivation_system, fear_system, value_system, humor_use, colloquialism,
group_importance_evidence
```

Every list slot holds **`[{"value": …, "level": …, "evidences": ["2024-01-01|conv_123"]}]`** — the
docstring says so (`types.py:56-57`) and the prompt enforces it
(`prompts/en/profile_mem_part1_prompts.py:38-52`). `project_helpers.py` splits
`projects_participated` into `ProjectInfo{project_id, project_name, entry_date, subtasks,
user_objective, contributions, user_concerns}` (`types.py:13-22`); `value_helpers.py` handles the
leveled slots; `skill_helpers.py` is a 62-line alias onto the same merge.
The **assistant** scene uses a different prompt (Part3, "90 personality dimensions") and asks for
exactly eleven fields (`profile_memory/extractor.py:697-703`):
`personality, way_of_decision_making, working_habit_preference, interests, tendency,
motivation_system, fear_system, value_system, humor_use, colloquialism, output_reasoning`.

**How a new fact merges into the object — two mechanisms, one LLM and one not.**

1. **The LLM merge, with an inertia prior.** The prompt is fed the *existing* profile
   (`participants_current_profiles`) and the transcript, and rules on each candidate
   (`profile_mem_part1_prompts.py:59-68`): "**No Conflict** … add it"; "**Conflict Detected** …
   perform a root cause analysis — Is the change **situational**? … **DISCARD**. Is the change a
   **permanent preference shift**? If there is strong evidence, **UPDATE**. If the conflict is
   ambiguous or lacks a clear reason: **DISCARD**", under the heading "**Principle of Inertia and
   Justified Change**: Existing profiles are considered correct but incomplete" (`:9`). The profile
   object is rewritten whole; `output_reasoning` is the audit trail of *why* it changed.
2. **The deterministic merge, no LLM.** Across groups/episodes, slots merge by exact `value`
   string: dedupe, union the `evidences`, and for leveled slots **keep the highest level**
   (`profile_memory/value_helpers.py:63-137`), using a bilingual 4-tier ordinal
   (`LEVEL_PRIORITY`: `低级|low|basic|beginner|初级|familiar|weak` = 1, `中级|medium|intermediate` = 2,
   `高级|high|advanced|strong|专家|expert` = 3, `value_helpers.py:19-28`).
   `merger.py:191-228` picks which strategy applies to which slot. Nothing ever *expires*: the object
   is monotone in the union, and only `level` can go up.

**`empty_evidence_completion.py` is the part worth stealing.** After the extraction call, the
extractor collects every slot that came back with a value and **no** evidences, sends them plus the
full transcript in one more LLM call, and merges the returned `evidences` back by structural
identity (`profile_memory/empty_evidence_completion.py:55-136`, merge in
`evidence_utils.py:208-256`). Then `remove_entries_without_evidence` prunes any surviving claim with
an empty `evidences` list (`evidence_utils.py:258-301`), and the extractor drops profiles whose 16
key slots are all empty (`profile_memory/extractor.py:348-384`). Net effect: **a profile claim
exists only if a dated transcript line vouches for it**, and the pointer format is
`YYYY-MM-DD|conversation_id` (`evidence_utils.py:64-91`). It works because the transcript is built
with ids in it: `[2024-01-01 10:30:00][conversation_id:65f…] Chen(user_id:user_103): content`
(`profile_memory/conversation.py:167-174`), the id set is collected from the MemCells
(`profile_memory/extractor.py:110-120`), and a cited id that is not in the set is dropped
(`value_helpers.py:223-230`).

**`discriminator.py` is a gate that is computed and thrown away.** `ValueDiscriminator.is_high_value`
asks a temp-0 LLM "does this MemCell contain new, concrete, attributable information about these 9
profile fields?" for the `group_chat` scene, or 7 fields for `assistant`, with the previous
`context_window = 2` MemCells as context, and thresholds on `min_confidence = 0.6`
(`profile_manager/discriminator.py:25-27,105-208`). Then `ProfileManager` overwrites the answer:

```python
# 💡 强制设为 True，跳过价值判别（用于调试）
is_high_value = True
confidence = 1.0
```
(`profile_manager/manager.py:182-185`), and the batch threshold is likewise hardcoded to 1 memcell
where the comment says "降低到 2 个" and the fallback default is 3
(`manager.py:86-87,122-123,207`). So in the shipped v1.0.0 path: **one LLM call per clustered
MemCell, discarded**. The `group_importance_evidence` machinery it feeds is real, though —
`speak_count / refer_count / conversation_count` aggregated per user per group, and
`merger.py:159-185` uses `is_important` to decide which group profiles contribute to a merged
profile (projects always use all of them).

**Versioning: the cheap kind.** The Mongo path overwrites `profile_data` in place and does
`existing.version += 1` (`profile_manager/mongo_profile_storage.py:65-80`); history is *not*
stored — `get_profile_history` returns a one-element list containing the current document, with the
comment "当前实现只返回最新版本，因为历史版本没有单独存储" (`:162`). The `core_memories` path is
better: `version` + `is_latest` with a **unique index on `(user_id, version)`**
(`document/memory/core_memory.py:20-24,130-141`) — a real append-only version chain.

**What each design buys.** Their object: one read = one document, a fixed vocabulary the model can
ask about by name, a level ordinal, per-claim evidence lists, and inertia (a profile that stops
flickering). Their costs: a slot is a **list of strings**, not a claim with its own validity —
`"Python / 高级"` merges only on exact string match, so "Python" and "python programming" are two
skills forever; nothing expires; the whole object is re-embedded and re-written per cluster.
Our one-row-per-claim: independent validity, independent retrieval, `correct` supersedes exactly one
claim, and the shelf is a namespace you can `catalog`. **The synthesis is cheap and specific:** keep
one row per claim, add `slot text` (a controlled vocabulary — the 17 names above are a good start
for `USR`), add `evidences text[]` in `YYYY-MM-DD|row_id` form, and add a 4-tier `level` smallint
for the leveled slots. That is three columns and it turns `USR/PREF` into a queryable profile object
without losing supersession.

## 4. Semantic memory and time

**Their "semantic memory" is not semantic facts — it is foresight.** The prompt: "You are an advanced
personal semantic analysis agent. Your task is to **predict** the specific impacts that a user's
latest MemCell event might have on their future personal behaviors, habits, decisions, and lifestyle"
… "**Associative Prediction, Not Summary**" … "must generate **exactly 10 predictions**, each not
exceeding 40 words" (`prompts/en/semantic_mem_prompts.py:102-115`). The code enforces the 10:
truncate above, log a warning below, no refill (`semantic_memory_extractor.py:109-116`), and it
embeds each prediction **inside the parse loop, one call per item** (`:275-288`) — 10 embedding
calls per episode, which is the cheapest thing in this file to fix and the most obviously wasteful.

**Validity is a dated interval, stamped at extraction.** Item fields: `content, evidence (≤30 chars),
start_time "YYYY-MM-DD", end_time "YYYY-MM-DD", duration_days int, source_episode_id`
(`types.py:237-251`). The extraction normalizes it three ways: `_clean_date_string` regexes the LLM's
date down to `^\d{4}-\d{2}-\d{2}$` or returns None (`:188-210`); `start_time` defaults to the
episode's date; and the two are made consistent in both directions —
`duration_days` without `end_time` → compute end = start + days; `end_time` without `duration_days`
→ compute the days (`:261-272`). The prompt's rule: "Prioritize extracting explicit time information
from the original text; if not available, make reasonable inferences… **Time cannot be null**"
(`semantic_mem_prompts.py:99`).

**How a query filters it: `current_time` (YYYY-MM-DD) → `start_time ≤ t ≤ end_time`, twice.**
The API takes `current_time` and parses it strictly (`agentic_v3_controller.py:338,349-356`); the
Milvus repository pushes the predicate server-side as a scalar filter on INT64 epoch seconds —
`filter_expr.append(f"(start_time <= {current_ts} and end_time >= {current_ts})")`
(`semantic_memory_milvus_repository.py:203-213`); the ES repository does the same predicate in
**Python, after** retrieving the hits (`semantic_memory_es_repository.py:326-350`); and the agentic
layer filters a third time on the way out
(`agentic_layer/memory_manager.py:1545-1571`). Same predicate, three implementations, two of them
post-hoc. Note the storage split: date **strings** in Mongo (`personal_semantic_memory.py:31-33`),
**epoch ints** in Milvus (`semantic_memory_milvus_repository.py:119-120`).

**Compare to our `valid_at/invalid_at`.** Ours live on `links`, not on the fact row, so a query
filtering facts by validity has to join. Theirs live on the row, so validity is free at read.
**Yes, it survives a Postgres port and it is the cheapest item in this file:** one
`valid_from timestamptz, valid_to timestamptz` pair on the fact row (or a `tsrange` + GiST index),
`COALESCE`-tolerant, filtered in the same WHERE clause as the shelf prefix. Their `duration_days` is
derived and storable as a generated column. The row shape to copy is the *combination*: a claim +
its evidence string + its validity window, in one row, embedded once.

## 5. Retrieval, in detail — the numbers, from code

There are **two retrievals in this repo**, and they do not agree. The **served** path
(`src/agentic_layer/*`) talks to Milvus + ES; the **evaluation** path
(`evaluation/src/adapters/evermemos/stage3_memory_retrivel.py`) builds local `rank_bm25` + numpy
indices per conversation and calls no daemons. Numbers differ: **RRF k = 60 served**
(`retrieval_utils.py:126`, called with `k=60` at `:225` and `agentic_layer/memory_manager.py:1390-1394`)
versus **RRF k = 40 in the eval config** (`evaluation/src/adapters/evermemos/config.py:48`
`hybrid_rrf_k: int = 40`, used at `stage3_memory_retrivel.py:647,755,773,811`). The eval is the path
that produced the published number. The function's own docstring in both files calls 60 "经验最优值"
(`stage3:207`).

**Fusion math.** Plain unweighted RRF, `Σ 1/(k + rank)`, per result set, no score normalization, no
weights (`retrieval_utils.py:123-153`, `multi_rrf_fusion` for n sets at `:234-299`).
`multi_query_retrieval` runs one `lightweight_retrieval` per refined query **concurrently** and fuses
the fused lists with the same k (`:302-406`). **A real defect in the served path:** fusion identity is
`doc_id = id(doc)` — the Python object address (`retrieval_utils.py:134,141,287`). Milvus hits and ES
hits for the same memory are built as separate dicts (`agentic_layer/memory_manager.py:1264,1318-1334`),
so they can never collide: an RRF hit on both lanes gets two entries in the fused list and
`final_results[:top_k]` spends slots on duplicates. The eval fixed exactly this — "🔥 修复：使用
event_id 作为唯一标识，而不是 Python 内存地址 … 导致无法去重" (`stage3:228-239`). The service was
never told.

**Candidate pool sizes.** Served: each lane asks for `max(top_k * 10, 100)` — at least 100 from Milvus
(`agentic_layer/memory_manager.py:1235`) and at least 100 from ES (`:1296`). Agentic (`AgenticConfig`,
`agentic_utils.py:83-113`, all read in code): round 1 emb 50 / bm25 50 → RRF → **top 20**; rerank →
**top 5** for the judge; on insufficient, **3** refined queries × **50** each → multi-RRF →
Round-1-20 + Round-2-deduped capped at **`combined_total = 40`** → rerank → **`final_top_n = 20`**.
Round-2 dedupe by `event_id` (`agentic_layer/memory_manager.py:1785-1794`) — the right key.
**Loop depth is 2 rounds, hardcoded** (round 1, one judge, round 2, one rerank — no `while`).

**The reranker.** Model `Qwen/Qwen3-Reranker-4B` at
`https://api.deepinfra.com/v1/inference/{model}` (`rerank_service.py:44-47,261`), POST
`{"queries": [query], "documents": [...], "instruction": …}` — a cross-encoder with an optional
natural-language instruction (`agentic_utils.py:107` sends "根据查询与记忆的相关性进行排序"; the eval
sends a much better one: "Determine if the passage contains specific facts, entities (names, dates,
locations), or details that directly answer the question." — `evaluation/.../config.py:62-64`).
Concurrency `asyncio.Semaphore(5)`; **retries 3 with exponential backoff `2**attempt`**; timeout 30 s
(`rerank_service.py:33-36,263-301`). Two things to note: batching splits the documents into
**a fixed 10 chunks** via `np.array_split`, not into `config.batch_size` batches
(`rerank_service.py:196-203` — `batch_size: 10` is loaded at `:35,52-53` and never used), so 40
candidates = ten 4-doc requests; and **score normalization is commented out** (`:331-335`), so the
raw reranker logit is returned as `relevance_score` and written into the result's `score` field
(`agentic_layer/memory_manager.py:1829`) — rerank scores and cosine similarities share one field.
Embeddings: `Qwen/Qwen3-Embedding-4B`, **dimensions 1024**, `encoding_format=float`, batch 10,
semaphore 5, retries 3 × `2**attempt` (`vectorize_service.py:50,56-65,289-307`).

**How the multi-level memories reach the prompt.** They mostly don't. Each retrieval call answers
**one `data_source`** — `episode | event_log | semantic_memory | profile`
(`agentic_v3_controller.py:280-291`), and the agentic path pins `data_source="episode"`
(`agentic_layer/memory_manager.py:1632,1760`). So "multi-level" is the *caller's* job: the demo asks
once and renders one list. Assembly (`demo/chat/session.py:341-388`): a system role line, then a
**second system message** with one line per memory —
`[i] <date> | subject | summary | episode` — then the last `conversation_history_size` turns, then
the question. **No token budget, no truncation of `episode`.** The eval is the same shape: `top_k =
response_top_k = 20` (`evaluation/.../config.py:67`), context = `"{subject}: {episode}\n---"` joined
under a header "Episodes memories for conversation between {speaker_1} and {speaker_2}"
(`evaluation/src/adapters/evermemos/stage4_response.py:23-26,95-108`).

**Is their insufficiency test automatable and cheap? Yes — and that is the finding.**
`check_sufficiency` (a) takes the **reranked top 5** (not 20 — rerank is what makes the judge input
small), (b) formats each as `[记忆 i] 时间: … 内容: … 相关性得分: 0.9123`
(`agentic_utils.py:118-157`), (c) asks one **temp-0, max_tokens 500** question with a strict JSON
contract `{is_sufficient, reasoning, missing_information[]}` (`:21-43,311-322`), (d) on any failure
**assumes sufficient** so the loop cannot spin (`:219-222,332-340`), and (e) hands
`missing_information` to the query-writer, a second call at **temp 0.4** (deliberate diversity,
`:394-398`) that must return 2-3 queries of 5-300 chars, not equal to the original, capped at 3
(`:225-268`). The eval's version of the prompt is the better template: it tells the judge to
decompose the query, scan, and — the operative line — "**If you are uncertain, err on the side of
caution and label it as insufficient. Do not guess.**" with three worked few-shot examples
(`evaluation/src/adapters/evermemos/prompts/sufficiency_check_prompts.py:12-67`). Cost, per the repo's
own doc: single round 2-5 s / ~500 tokens / ~$0.001; second round 5-10 s / ~1,500 tokens / ~$0.003,
"基于 GPT-4 的估算值" (prose estimate, `docs/dev_docs/agentic_retrieval_guide.md:184-191`). The
parent's measured version: `agentic` median 6.7 s (`gpt-4.1-mini`) of which EverOS's own work is
**0.1 s**, LLM 3.8 s, **rerank 1.9 s**, embedding 0.8 s; the second round fires on **12 of 30**
searches there, 20/30 for `claude-haiku-5.5`, 21/30 for `qwen3-32b` (fetched 2026-12-10, locomo.md
appendix).

**Against our browsed arm.** We loop `memory_search` on agent judgment inside the model's own
turn; they run a fixed 2-round pipeline outside it, with the judgment made by a 500-token temp-0
call on 5 reranked rows. Theirs is automatable, cacheable, and — at 40-70% second-round rate — it
has a measurable trigger profile we do not have. The portable piece is small: rerank our fused top-20
to 5 with a cheap scorer, ask one JSON question, and record `is_sufficient` + `missing_information`
in `turns.injected` so we can measure our own second-round rate. The `loop_passes` knob (§"task-based
loop-passes") is the same idea applied to the answer, not the retrieval.

## 6. The four stores — what each answers, and what it buys over Postgres

`docker-compose.yaml` ships **six** containers, not four: `mongodb` 7.0 (`:5`), `elasticsearch`
8.11.0 (`:28`, `-Xms1g -Xmx1g`, host port 19200), `milvus-etcd` (`:56`), `milvus-minio` (`:76`),
`milvus-standalone` v2.5.2 (`:97`), `redis` 7.2 (`:123`). Milvus brings two of its own.

| store | the query it answers | what it buys over Postgres |
|---|---|---|
| **MongoDB** | "give me the episode/event-log/memcell document, and its original messages" — the source of truth, keyed by `(user_id, timestamp↓)` / `(group_id, timestamp↓)`; `timestamp` is the shard key (`document/memory/memcell.py:76,147-183`) | nothing we lack: JSONB + the same two composite indexes |
| **Elasticsearch** | BM25 over jieba-pre-tokenized text: top-10 query terms by "smart text score", each a `match` on `search_content` with `boost = word_score`, `minimum_should_match: 1` (`repository/episodic_memory_es_repository.py:287-319`); index `episodic-memory`, **3 shards**, analyzers `whitespace_lowercase_trim_stop` (`elasticsearch/memory/episodic_memory.py:12,59-99`) | a term-importance boost we don't have; our window+idf arm covers the rest. Tokenization is done **in the app** (jieba) and stored pre-split, so ES is not doing the linguistics |
| **Milvus** | HNSW COSINE, **dim 1024, M=16, efConstruction=200**, scalar-filtered by `user_id`/`group_id`/`participants`/`timestamp` and by `start_time ≤ t ≤ end_time`; optional `radius` similarity floor (default `None`) (`milvus/memory/episodic_memory_collection.py:29-122`, `repository/semantic_memory_milvus_repository.py:189-229`, `:22`) | nothing: pgvector HNSW does the same, and the scalar filters are ordinary WHERE clauses |
| **Redis** | three jobs: the per-group message buffer `chat_history:{group_id}` (24 h TTL, `agentic_v3_controller.py:192-194`); an arq task queue (`src/core/asynctasks/task_manager.py`); Lua re-entrant distributed locks (`src/core/lock/redis_distributed_lock.py:129`); plus a partitioned group-queue with consumer join/exit/rebalance (`src/core/queue/redis_group_queue/redis_msg_group_queue_manager.py:1562 lines`) | the queue and the lock, genuinely. `SELECT … FOR UPDATE SKIP LOCKED` + `LISTEN/NOTIFY` covers most of it on one box |
| *(Postgres)* | **a scaffold**: `SQLModel` `AuditableModel` (created/updated/deleted + `_by`, `core/oxm/pg/audit_base.py:26-57`) and a soft-delete repository interface (`core/oxm/pg/base_repository.py`); `src/migrations/{mongodb,postgresql}/__init__.py` are **0 bytes** (measured). Four files mention Postgres at all (grep) | — |

**How thin the adapter layer is.** `src/core/oxm/` ("object-XML", their ORM-idiom) is
**3,578 lines** across the four stores (measured 2026-12-10, `find src/core/oxm -name '*.py' -exec cat
{} + | wc -l`): Milvus 1,273, ES 1,063, Mongo 1,047, PG 195. Above it, the per-type repositories are near-duplicates: three ES
repositories (634 + 339 + 391 lines) and three Milvus repositories (354 + 370 + 398) that differ
mainly in field names and the index/collection they point at, plus three converter pairs
(`adapters/out/search/{elasticsearch,milvus}/converter/*.py`). Every write fans out by hand —
`save_memories` writes each episode to Mongo, then ES, then Milvus, with a `flush()` for
searchability (`src/biz_layer/mem_memorize.py:484-520,610-613`), and MemCells go through a
dedicated `MemCellSyncService` (`biz_layer/memcell_sync.py:59-110`). **The three-write fan-out is
the cost of the four stores, and it is the part we do not pay.** The one idea in this section worth
carrying: **the boost-by-term-importance** in the ES query (`:287-311`) — rank the query's tokens,
keep the top 10, weight each by a "specificity" score. Our lexical arm scores documents, not query
terms; adding a term-weight step is a Postgres-side change, no daemon.

## 7. The evaluation harness — is the shape worth porting? Yes

**Four stages, pluggable system, resumable, per-question JSON.**
`uv run python -m evaluation.cli --dataset locomo --system evermemos [--run-name baseline] [--smoke]`
(`README.md:379-410`). `Pipeline.run` is a straight line add → search → answer → evaluate, each stage
gated on `completed_stages` and each writing its own JSON (`evaluation/src/core/pipeline.py:167-354`);
`--smoke` clips to conversation 0, first N messages, first M questions (`:364-429`);
`--run-name` namespaces the output dir `results/{dataset}-{system}-{run-name}/` and the checkpoint
file (`:74`, `checkpoint.py:31`); `post_add_wait_seconds` is a real countdown stage for
API-backed systems (`pipeline.py:196-225`). Outputs: `report.txt` (accuracy, total, correct),
`eval_results.json` (per question, grouped by conversation), `answer_results.json` (answer **and the
formatted context that produced it**), `search_results.json`, `pipeline.log`
(`README.md:190-195`, `pipeline.py:431-465`).

**The checkpoint shape is the best small design in the repo.** Two layers: a stage-level
`checkpoint_{run}.json` holding a `completed_stages` set, plus per-stage artifacts where **the
output file is the checkpoint** — "Add 阶段的 checkpoint 策略：… 不需要额外的 checkpoint 文件，直接检查
memcells 目录即可 // 文件本身就是 checkpoint" (`checkpoint.py:183-186`); search saves per conversation
(`:224-239`); answer saves every `SAVE_INTERVAL = 400` questions to
`responses_checkpoint_{n}.json` and the resume picks the max-n file (`:276-324`,
`stage4_response.py:349-379`). Cross-stage re-runs are done by hand: delete a stage from
`completed_stages` in the JSON (`README.md:269-277`).

**The adapter abstraction** is four methods — ingest / search / answer / `build_lazy_index` —
registered by name (`adapters/registry.py`, `@register_adapter("evermemos")` at
`adapters/evermemos_adapter.py:43`), with four systems shipped (evermemos local, mem0/memos/memu
over HTTP) and three datasets (LoCoMo native; LongMemEval and PersonaMem auto-converted to a
LoCoMo-shaped JSON by `converters/`).

**What is scored, with what judge.** `llm_judge` (LoCoMo, LongMemEval) sends question + gold +
generated to **`gpt-4o-mini` at temperature 0**, parses `{"label": "CORRECT"|"WRONG"}`, runs
**`num_runs: 3` per question**, computes each run's accuracy over all questions, and reports
**mean ± std** across runs (`evaluators/llm_judge.py:38-39,82-158,200-219,244-257`;
`config/datasets/locomo.yaml:14-18`). The judge prompt is the standard generous LoCoMo one ("you
should be generous with your grading… as long as it touches on the same topic as the gold answer")
(`config/prompts.yaml:7-30`). LoCoMo **filters category 5** (adversarial)
(`config/datasets/locomo.yaml:20`). `exact_match` handles PersonaMem's multiple choice.
Note the variance being measured: the three runs judge the **same** generated answer, so
`std_accuracy` is judge variance, not answer variance.

**What "92.3% on LoCoMo (LLM-Judge)" would actually produce.** `README.md:42` states it with no
configuration attached — README says. The configuration the code in this snapshot carries is:
**answer model `openai/gpt-4.1-mini`** via OpenRouter (`config/systems/evermemos.yaml:12`,
`evaluation/src/adapters/evermemos/config.py:70-78`), **judge `gpt-4o-mini` ×3**
(`config/datasets/locomo.yaml:14-18`), retrieval **`mode: agentic`**
(`config/systems/evermemos.yaml:17-18`, `config.py:33`), **RRF k = 40** (`config.py:48`),
`response_top_k = 20` **episodes only** (`config.py:67`, `stage4_response.py:95-108`), category 5
filtered, embedding `Qwen3-Embedding-4B` @1024 and reranker `Qwen3-Reranker-4B`.
**And in that snapshot the eval disables three of the six memory types**:
`enable_semantic_extraction = False`, `enable_clustering = False`,
`enable_profile_extraction = False` (`evaluation/src/adapters/evermemos/config.py:17-19`).
So the number is produced by **MemCell episodes + event-log facts + the agentic loop**, with no
profile and no foresight rows in the context — a fact the README's one-liner does not suggest.
The parent's current disclosure is far better: 94.61% is the **best of three `agentic` runs**
(mean 93.03 original / 94.00 re-judged), 1,540 questions, and the page prints per-run scores, the
per-stage model, and the judge (`fetched 2026-12-10, benchmarks/locomo.md`).

**Port verdict.** Our LME harness (500 questions, 10,960 turns, 6 types + `_abs`,
`terminal/tools/lme_harness.py`, retrieval-only arm `tools/lme_retrieval_ab.py`) already has the
dataset and the panel. Adopt three things from them: (a) **stage-per-file with `completed_stages`**,
so a retrieval change re-runs search+answer and not the 4-hour ingest; (b) **`--run-name`** as the
A/B directory, with `report.txt` + `eval_results.json` + `answer_results.json` **carrying the
formatted context per question** — we currently cannot diff *what the model saw* between two panel
runs; (c) **`num_runs: 3` judge with mean ± std** on the same answers, which matches our bench rule
of at least three repeats. Their `--smoke` (conversation 0, 10 messages, 3 questions) is a good
shape for a 90-second pre-flight.

## 8. The engineering worth stealing regardless

- **DI container** (`src/core/di/`, 626-line container + decorators): Spring in Python —
  `@component/@service/@repository/@controller(name, scope, lazy, primary)`, interface→many
  implementations with a `primary` tiebreak, `mock_impl` + a global mock mode, factory beans,
  **circular-dependency detection with a readable message**, package scanning, contextvar user
  context propagated into tasks (`di/README.md:1-50`, `decorators.py:14-199`). Genuinely nice;
  also the reason a call site reads `get_bean_by_type(EpisodicMemoryEsRepository)` instead of
  importing it. For a one-box Python server, our module-level singletons are cheaper.
- **arq task layer** (`src/core/asynctasks/task_manager.py`): `@task(retry_config, timeout=300)`,
  `RetryConfig(max_retries, retry_delay=1.0, max_retry_delay=60.0)`, task registered by decorator →
  scanned → enqueued with the caller's user context carried across the process boundary
  (`execute_task_with_context:350`), plus `cancel/delete/list/get_task_count`. Redis-backed.
- **Distributed lock** (`core/lock/redis_distributed_lock.py`): Lua `PEXPIRE` renewal (`:129`),
  owner = process+coroutine (`:220`), **re-entrant with a counted depth** (`get_reentry_count:390`),
  usable as `async with distributed_lock(...)` or `@with_distributed_lock` (`:470,517`). It is
  defined in the memorize path and **commented out** (`biz_layer/mem_memorize.py:710-713`,
  and the "TODO: 实际项目中应该加锁避免并发问题" at `:904`).
- **Group queue** (`core/queue/redis_group_queue/`, 1,562 lines + Lua): hash-partitioned groups,
  consumer join/exit/keepalive, automatic rebalancing, inactive-owner cleanup, stats. The most
  over-built file relative to what v1 uses.
- **`scene` as a per-conversation strategy switch** — the idea to take. `scene` is required on
  `/memorize` (`README.md:344`), stored on `conversation_meta` with an index
  (`document/memory/conversation_meta.py:39,113-118`), flows into `MemorizeRequest.scene`
  (`memory_layer/memory_manager.py:49`), and at the boundary picks the profile pipeline:
  `profile_scenario = "assistant" if scene.lower() in ["assistant","companion"] else "group_chat"`
  (`biz_layer/mem_memorize.py:148`), which selects the discriminator prompt
  (`profile_manager/discriminator.py:86-89`), the extractor call
  (`profile_manager/manager.py:355-358` → `extract_profile_companion` for assistant), the slot set,
  and the cluster callback. **One string, chosen by the client at ingest, steers extraction, the
  field vocabulary, and the value gate.** Strata's analogue: a per-shelf `scene` that picks the
  clerk's prompt and its field vocabulary — a config dict, no daemon.
- **Config shape**: `.env` via `env.template` is the whole runtime surface —
  `LLM_MODEL=x-ai/grok-4-fast` (`:27`), `LLM_TEMPERATURE=0.3` (`:30`), `LLM_MAX_TOKENS=32768`
  (`:31`), `DEEPINFRA_EMBEDDING_MODEL=Qwen/Qwen3-Embedding-4B` + `DEEPINFRA_DIMENSIONS=1024`
  (`:43,49`), `DEEPINFRA_RERANK_MODEL=Qwen/Qwen3-Reranker-4B` (`:53`), `REDIS_DB=8` (`:66`),
  `MEMORY_LANGUAGE=zh` (`:112`). Prompt language is a **module-import-time** switch:
  `MEMORY_LANGUAGE = os.getenv('MEMORY_LANGUAGE','en')` then `from .{zh|en}.… import …`
  (`src/memory_layer/prompts/__init__.py:22-102`), so it is fixed per process and the docs say so
  ("需要重启应用才能生效", `:113-119`). Note `ConvMemCellExtractor` imports the **zh** boundary
  prompt directly (`conv_memcell_extractor.py:23`) and only the eval variant is switched
  (`:63-74`) — a language bug waiting for an English demo.
- **Two staleness notes to keep us honest about our own docs.** `config.json` is a legacy path map
  whose root is a developer's desktop: `/Users/admin/Desktop/episode_memory/memsys`
  (`config.json:8`). `pyproject.toml` says `name = "memsys"`, `version = "0.1.0"`,
  `requires-python = ">=3.12,<3.13"` (`:2-6`) while the README says "Python 3.10+"
  (`README.md:236`); deps include langgraph, langchain, torch, sentence-transformers and aiokafka
  for a read path that uses none of them.

---

## What to take, ranked

| # | take it | from (code path) | touches in Strata | cost |
|---|---|---|---|---|
| 1 | **Evidence-pointer claims**: emit the cited row id inside the prompt lines (`[ts][conversation_id:X] speaker: text`), require `evidences` per claim, validate ids against the set that exists, run one completion pass for empty evidence, then prune claimless entries | `profile_memory/conversation.py:167-174`, `extractor.py:110-120,386-396`, `evidence_utils.py:64-91,258-301`, `empty_evidence_completion.py:55-136` | a fact column `evidences text[]` (`YYYY-MM-DD|turn_id`); the clerk prompt; one extra clerk pass for evidenceless rows; prune at write | **cheap** |
| 2 | **Slot vocabulary + level + inertia**: `slot` (their 17 names), `level` (4-tier bilingual ordinal), merge = union evidences, keep max level; conflict rule "situational → discard, permanent shift with strong evidence → update" | `profile_memory/types.py:54-81`, `value_helpers.py:19-28,63-137`, `prompts/en/profile_mem_part1_prompts.py:9,59-68` | `USR`/`PREF` rows gain `slot`, `level`, `evidences`; the clerk prompt gets the inertia clause; `catalog` groups by slot | **cheap** (day with a migration) |
| 3 | **Automatable insufficiency judge on the reranked top-5**, one temp-0 JSON call, 2-round cap, temp-0.4 query writer, `missing_information` fed forward, fallback = assume sufficient. Price it with their own numbers: the LLM round is worth **+0.97 points for 25× the latency** (hybrid 93.64 at 0.27 s → agentic 94.61 at 6.7 s), and it fires on 12 of 30 searches | `agentic_utils.py:21-43,83-113,118-157,273-340,343-406`; eval prompt `sufficiency_check_prompts.py:12-67` | the browsed arm: a `sufficiency` step + a `turns.injected.is_sufficient` column so the second-round rate is measurable (theirs: 12-21/30) | **cheap** (1 LLM call ≈ our aux judge lane) |
| 4 | **Validity on the row, filtered server-side**: `start_time/end_time/duration_days` stamped at extraction, dates normalized to `YYYY-MM-DD`, both fields derived from each other when one is missing | `types.py:237-251`, `semantic_memory_extractor.py:188-210,261-272`, `semantic_memory_milvus_repository.py:203-213` | move `valid_at/invalid_at` from `links` onto the fact row (or add them there); one `tsrange`/GiST index; `?current_time=` on `memory_search` | **cheap** |
| 5 | **Foresight rows as a lane**: per episode, exactly N dated predictions ≤40 words with an evidence string; truncate over, warn under; embed once per row | `semantic_mem_prompts.py:102-197`, `semantic_memory_extractor.py:109-116` | a `FOR` shelf + one clerk sub-call per episode; `duration_days` as a generated column | **day** |
| 6 | **Harness: stage-per-file checkpoints, `--run-name` A/B dirs, per-question context in `answer_results.json`, judge `num_runs=3` mean±std** | `evaluation/src/utils/checkpoint.py:31-35,175-186,224-324`, `core/pipeline.py:167-354,431-465`, `evaluators/llm_judge.py:82-158` | `lme_harness.py` + `lme_retrieval_ab.py`: stage files under `bench/p1/`, a run-name directory, log the injected block per question | **day** |
| 7 | **Episode lane** (mid-grain): one row per boundary with `participants[]`, `subject` (searchable title, 10-20 words), `summary` (50-100 words), `episode` (narrative with `relative (absolute date)` dual format, names not pronouns), and a `seq` range over the turns inside it | `episode_mem_prompts.py:18-37`, `episode_memory_extractor.py:436-510`, `document/memory/episodic_memory.py:19-41` | a `kind='episode'` lane + a boundary pass on ingest; the prompt contract is copy-pasteable | **day** |
| 8 | **Online cluster object as a write trigger**: per-group clusters with a running-mean centroid, `cluster_counts`, `cluster_last_ts`, membership = best centroid cosine ≥ 0.65 **and** |Δt| ≤ 7 days, plus a persisted state document | `cluster_manager/manager.py:94-107,347-371`, `config.py:18-19` | a `clusters(shelf, centroid vector, n int, last_ts timestamptz)` table; assignment = nearest centroid above threshold; the trigger for a background profile rewrite | **day** |
| 9 | **`scene` as a per-conversation extraction-strategy switch**, stored and indexed at ingest | `document/memory/conversation_meta.py:39,113-118` → `biz_layer/mem_memorize.py:148` → `profile_manager/manager.py:355-358` | a `scene` column on the conversation, a dict mapping scene → clerk prompt + slot vocabulary | **cheap** |
| 10 | **Term-importance boosting in the lexical arm**: score the query's own tokens, keep the top 10, boost each term's match by that score, `minimum_should_match: 1` | `episodic_memory_es_repository.py:287-319` | the window+idf arm: a per-query term-weight pre-pass, in SQL | **cheap** |
| 11 | Re-entrant Redis lock + arq tasks with user-context propagation | `core/lock/redis_distributed_lock.py`, `core/asynctasks/task_manager.py` | the clerk's write fence | **needs-a-daemon** (Redis; `SKIP LOCKED` is the Postgres answer) |
| 12 | Kafka/Redis group queue with partition rebalancing and consumer keepalive | `core/queue/redis_group_queue/redis_msg_group_queue_manager.py` | nothing on one box | **needs-a-daemon** |

## What not to take

1. **Four stores for one memory.** Each of Mongo/ES/Milvus answers a query Postgres answers; the
   real cost is the hand-written fan-out (`mem_memorize.py:484-520`, `memcell_sync.py:59-110`) and
   the 3,578-line `oxm` shim. Milvus drags etcd and MinIO with it (`docker-compose.yaml:56,76`).
   The parent cut to Markdown + SQLite + LanceDB (fetched 2026-12-10).
2. **RRF keyed on `id(doc)`** in the served fusion path (`retrieval_utils.py:134,287`) — it double-
   counts every memory found by both lanes. Fix (dedupe on a stable id) is free; the pattern is not.
3. **Unbounded prompt assembly**: `[i] date | subject | summary | episode` with no budget
   (`demo/chat/session.py:360-378`), `top_k = 20` episodes of a narrative each. We have
   `evidence_chars`/`evidence_budget` and the tier-3 block; keep them.
4. **A gate whose answer is thrown away** (`profile_manager/manager.py:182-185`) and a
   `_truncate_evidences` that no longer truncates (the loop is commented out; it returns everything
   deduped — `merger.py:48-107`). Name-verb-assertion drift; our own field-name law in reverse.
5. **Whole-object profile rewrite with version+1 and no stored history**
   (`mongo_profile_storage.py:65-80,162`) — one row per claim plus supersession keeps the whole
   trail for free, and `cites:[ids]` can grade it.
6. **Ten embedding calls per episode, one per prediction, inside the parse loop**
   (`semantic_memory_extractor.py:275-288`); the batching service exists 400 lines away.

## Where we are clearly ahead

1. **The read surface.** Six verbs on one endpoint — words, `class` (a drawer newest-first),
   `catalog` (the map of shelves), `cites:[ids]` (grades a citation against `turns.injected`, answers
   `fact:<id>:<sha8>`), `page` (a standing answer), `code` (a file path joined to the repo graph) —
   against EverMemOS's two retrieval endpoints, each answering for **one** `data_source`
   (`agentic_v3_controller.py:280-291`, `fetch_mem_service.py:379-560`), with multi-level assembly
   left to the caller. Shelf classification is a namespace a model can navigate unaided;
   `(user_id, group_id, data_source, memory_scope)` is a lookup.
2. **Corpus beside the facts, in the same store.** 33,475 document chunks with vectors, section and
   paper metadata, and a routing map on `DOC/FOUNDING`, in the same Postgres and the same retrieval
   arms as the 4,813 facts (box read). EverMemOS's v1 is conversation-only: no documents, no
   citations to a file, no page-level object. (The parent's Markdown pivot is an acknowledgment of
   exactly this gap.)
3. **Provenance that is queryable, and a scar that survives.** `correct` supersedes exactly one
   parent and inherits its shelf; `purge` writes sha256 + a 200-char head to the `purges` ledger
   before the row goes (3,092 rows read 2026-12-01); `cites` grades a citation against what was
   actually injected. EverMemOS's profile version is an integer with no history
   (`mongo_profile_storage.py:162`), evidences are strings in a JSONB list with no accessor, and
   MemCell `extend` is a free-for-all (`document/memory/memcell.py:99`).
4. **Prefill economics.** A tier-2 standing cartridge that reuses ~75k of 75k prompt tokens
   (measured 2026-12-01) is a cost structure a per-message LLM pipeline has no analogue for: their
   9 calls/boundary and 2-5 s agentic search are paid fresh every time; the parent's own
   measurement says 0.1 s of a 6.7 s `agentic` search is the memory system and the rest is models.

## Open questions to take to the owner

1. **Boundary detection: adopt the grain, or the mechanism?** The parent's own A/B says per-message
   ("step") segmentation is worth **+0.26 points** for 10× the boundary calls (94.61 vs 94.35,
   ~550 vs ~320 episodes per LoCoMo run). Do we want an episode lane at all, and if so: a cheap
   embedding-similarity boundary (our k=8 kNN graph costs 0.423 s, 0 tokens) with the LLM only as a
   tiebreak, or their one-LLM-call-per-add?
2. **Slot vocabulary: how many, and who owns the list?** Their 17 slots (Part1/Part2) plus 90
   dimensions (Part3) are a design opinion. `USR/PREF` has ~4,813 facts and no slots. Is a fixed
   controlled vocabulary a win for a store that also has free shelves — and do we ship 17 names, or
   let shelves be the vocabulary and add `slot` only to `USR`?
3. **`evidences` as a column: what is the pointer, and does it survive compaction?** Their
   `YYYY-MM-DD|conversation_id` assumes conversation ids outlive the conversation. Ours would be
   `turn_id` (or `doc|file:n`). What happens when compaction retires turns — do evidences dangle,
   and do we care (the `cites` verb would then grade against a tombstone)?
4. **Foresight rows: 10 per episode is a lot.** At ~320 episodes per LoCoMo run that is 3,200 rows
   of model-predicted futures, each with a validity window, and they are retrieved as a first-class
   lane. Which of our benchmarks would show that paying off — LongMemEval's temporal types, or is
   this a companion product feature?
5. **The second-round rate is the number we don't have.** Their measured 12-21 of 30 searches need
   a second round. Our browsed arm's second-call rate is unmeasured. Add `is_sufficient` to
   `turns.injected` and read it off the next LME panel run — before deciding whether the browsed
   arm should be a pipeline step.
6. **RRF k: 40 or 60?** They ship 60 in the service, 40 in the eval, and call 60 "empirically
   optimal" in a docstring. Ours is `fusion interleave` with `graph_weight 0.8`. Worth one panel day
   on k ∈ {20, 40, 60} against our current interleave, on the frozen LME panel — the cheapest
   retrieval knob we have.
7. **Which EverMemOS should we be comparing against?** This clone is the v1.0.0-era four-database
   tree; the parent at v1.8.0 is Markdown + SQLite + LanceDB with reflection, agent-side
   `cases/skills`, and orthogonal `agent_id/app_id/project_id/session_id` keys. If the spikes folder
   is a survey of the field, a second file on EverOS 1.8 is worth a slot (its LongMemEval number,
   94.00% on the same 500 questions we panel, is directly comparable).
