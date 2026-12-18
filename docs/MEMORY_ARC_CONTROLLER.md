# Memory arc-controller: arc-decide as executive around the primary LLM

`arc-decide-0.4b-v0.3` (`serve/decision.py`, CPU-only via `/v1/systemone`)
sits beside the primary LLM as a fast executive controller. The primary model
this targets is Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`); this repo's
engine families are unchanged - the controller is model-agnostic, and the
Mistral-specific surface is the sampling/effort vocabulary below. There is no
multi-model `model_tier` routing and no two-model escalation.

## Laws (never violated)

1. **Prefix KV preserved.** System prompt and history bytes stay identical
   across turns. Every per-turn hint (recall block in tail mode, abstention
   marker, conciseness line, loop hint, pre-flight refusal) rides the last
   user turn. Tool definitions are rendered into the template prefix
   (`render_prompt(messages, tools=...)`), so dynamic tool pruning would bust
   prefix reuse - `dynamic_tool_loading_enabled` therefore only *decides*
   load picks (into ctx); it does not prune `tools` by default.
2. **One batched `decide()` per boundary** - pre-turn, rerank window, draft
   verify, tool pre-flight, satisfaction, compaction span: one encoded state,
   all needed keys in one ask (verified live: 26 keys, one call, 1.3 s).
3. **512-token foreground cap**: long passages are windowed (~1100 chars,
   200 overlap) and max-pooled; raw multi-thousand-token sessions are never
   sent to `relevant`/`supported` expecting the tail to survive.
4. **Short facts are ranked, never hard-cut at `relevant < 0.5`** (passages
   were trained from paragraphs). The abstention floor is on
   `max(relevant)` across the pool (`recall_min_relevant`).
5. **Graceful degradation**: decision model off/down/over-cap -> every helper
   returns None and the old path runs byte-identical. Token-count mirror
   routes (`count_only`) ask nothing. The CPU coordinator lock is untouched.
6. **Every behaviour is flag-gated in `decision_model` config**
   (`strata_control/helper_config.DECISION_DEFAULTS`). Owner law
   (2026-12-18): the decision model runs at **idle/write time like the
   embedder** — curation dedup/grounding in the background, `memory_remember`
   guards on demand when the LLM writes — and **not in the per-turn retrieval
   path**. Retrieval is the LLM's own `memory_search` tool over the hybrid
   store (the persona law); the pre-turn batch and rerank ship **off** (they
   cost seconds per turn) and flip on with one bool for A/B. Cheap shaping
   with no model call (temporal order/timestamps, session diversity) and
   idle hygiene ship on. The Phase 2/3 executive features are opt-in. The
   decision model is CPU-only ONNX (`CPUExecutionProvider`) — never GPU, so
   VRAM stays with the engine's hot experts. **Per-turn injection is removed**
   (owner law 2026-12-18): `request_state` returns messages byte-identical and
   builds only the tool/journal ctx; `block_for`/`turn_block_for` remain as
   offline bench instruments (tools/m4_*, eval scripts) and are no longer
   called from the chat path. `memory.inject`/`block_position` config keys
   remain parseable but inert.

## Phases

- **1.1 Dedup contradiction** (`tools/curate_loop.py:dedup_decision`):
  both-high -> duplicate (no judge); mixed -> LLM judge; both-low ->
  contradiction check at `cos >= dedup_contradiction_sim` (0.70), judge unless
  the check says no-conflict (< 0.5). Supersession already stamps
  `invalid_at`/`superseded_by` (the chain rows carry both).
- **1.2 Standalone expansion** (`decision.resolve_query`,
  `standalone_expansion_enabled`): `standalone < 0.5` joins the last 4 prior
  user turns into the retrieval query before embedding/BM25.
- **1.3 Rerank + abstention** (`recall_rerank_enabled`,
  `recall_min_relevant`, `recall_candidate_k`, `recall_rerank_top_n`):
  wider hybrid pool, parent-episode text when the hit carries it
  (`parent_text`/`episode_text` provenance), windowed max-pool, relative
  order; pool max below the floor suppresses hits and (in the offline block
  path) returns `[Memory search: no relevant stored entries found]` (never
  pinned in the head block).
- **1.4 Shaping**: preference-safe retrieval (`pref_recall` custom noul +
  `needs_retrieval >= pre_recall_threshold`, measured 0.3); per-session
  diversity (`session_diversity_cap`, demote-not-drop); temporal order +
  `[Session date: YYYY-MM-DD]` (`temporal_timestamps_enabled`); shelf routing
  (`shelf_route_decision_enabled`): `route_shelf` choice over the store's own
  shelves, `max(fits) < 0.5` -> global search; the pick is passed only when
  the router is on its DEMOTE arm (`0 < route_demote < 1`, the additive arm).
  On the FILTER arm (`route_demote` 0) the pick is recorded in ctx but search
  stays global - a hard exclusion is never applied from a decision read.
  Temporal reorder has its own switch (`temporal_order_enabled`, on by
  default with the memory layer).
- **1.5 Write guards**: `remember_case(gate_source=...)` gates on
  `supported` + `goal_status` for direct callers (`tool_remember` pre-gates
  and is judged once); `memory_remember` injection guard already existed -
  `remember_supported_enabled` adds `supported` grounding for plain writes.
  `profile_max_lines` was already enforced in the profile page (Phase 7).
- **2.1/2.2 Mistral route**: sampling card `mistral5nano`
  (temperature 1.0, top_p 1.0, min_p 0.005) in `MODEL_CARD_SAMPLING`;
  `decision.mistral_sampling(effort)` always passes `reasoning_effort`
  explicitly (low/high/max; omitted would default high). Effort mapping
  (`effort_routing_enabled`, `map_effort`): low = routine/memory, high =
  coding/multi-hit/medium, max = `needs_math`, high complexity/reasoning.
  Curation calls force `reasoning_effort="low"` on the Mistral route
  (`curate_loop.ask`). `long_output < 0.4` (not code) adds a conciseness
  line + `concise_max_tokens` cap. Thinking tokens never enter poll checks:
  journal/draft paths read content deltas only (existing law).
- **2.3 Tool groups**: `load_group:`/`load_tool:`/`branch` ride the pre-turn
  batch behind `dynamic_tool_loading_enabled`; picks land in ctx
  (`arc_pre_turn`). This server has no tool-group/mode registry, so the
  server populates tool names only (`groups`/`modes` stay empty params on
  `pre_turn`); no `tools` rewriting (law 1).
- **3.1 Draft verify** (`draft_verify_enabled`): one batch over
  {message, sources, answer} (thinking excluded, windowed), keys
  `placeholders/sources_lack/cites_sources/missed_tool/answer_outcome/
  needs_clarification`; retry once iff `needs_retry` (placeholders >= 0.5,
  missed_tool >= 0.6 with tools, sources_lack >= 0.7 with memories injected,
  incomplete outcome). Non-streaming plain path only (OpenAI route); the
  surviving draft is the one journaled.
- **3.2 Pre-flight** (`tool_preflight_enabled`): per tool call, one batch
  (`right_tool`, `action_risk`, `induced_by_untrusted`, per-rule `policy`
  nouls from `tool_preflight_rules`); block on induced >= 0.6, risk >
  `tool_risk_threshold`, or any policy fail. `scan_tool_outputs` selective
  arm (`selective_tool_scan_enabled`): only untrusted outputs (web/browser/
  OCR/URL-named tools) get the injection warning. `loop_hint` is now one
  batch including `result_used`.
- **4. Store hygiene**: `MemoryService.idle_hygiene()`
  (`idle_hygiene_enabled`): oldest never-shown facts with
  `memory_worthy < 0.3` retire via `invalidate()`; `tag:<slug>` stamps
  provenance tags. Compaction gate (`decision.compaction_plan`, pure
  `compaction_decision`): per span one batch {memory_worthy, result_used,
  goal_status} -> evict/enqueue index lists (enqueue-to-store before
  eviction is the caller's law; compaction itself is client-side in this
  architecture - there is no server eviction point to gate). Satisfaction
  (`satisfaction_loop_enabled`): {goal_met, frustrated, reaction,
  gap_reason, unanswered_reason} at turn boundaries; recovery
  (frustrated >= 0.6 or goal_met < 0.4) bumps next effort low->high->max
  in ctx. Auto-CASE emission rides the existing `remember_case` gate.

## Flipping flags

All keys live in the `decision_model` block of the server config. Setup
writes them from `DECISION_DEFAULTS`; `merge_defaults` fills any key an
older config lacks, so flipping in the file is the only step (restart the
server to apply). Set a memory flag `false` and that arm returns to the
Phase-7 path byte-identical; set an opt-in feature `true` to try it.

On by default (idle/write-time + free shaping): `temporal_order_enabled`,
`temporal_timestamps_enabled`, `session_diversity_cap` (4),
`remember_supported_enabled`, `idle_hygiene_enabled` (plus the Phase-7
curation toggles `claim_grounding`/`ome_noise_filter`/`dedup_prefilter`,
which run in the background sweep).
Opt-in (retrieval-path decision calls — seconds per turn, flip on only to
A/B them): `pre_turn_batch_enabled`, `standalone_expansion_enabled`,
`shelf_route_decision_enabled`, `recall_rerank_enabled`.
Opt-in (executive features): `effort_routing_enabled`,
`draft_verify_enabled`, `tool_preflight_enabled`,
`dynamic_tool_loading_enabled`, `satisfaction_loop_enabled`,
`selective_tool_scan_enabled`.

```json
"decision_model": {
  "pre_turn_batch_enabled": true,
  "recall_rerank_enabled": true,
  "effort_routing_enabled": false,
  "draft_verify_enabled": false
}
```

Costs to know before flipping the opt-ins on: the pre-turn batch is one
extra decision call per turn, rerank is one call per candidate window
(the shipped 32-candidate pool is the main added latency - lower
`recall_candidate_k` to shrink it), draft verify can regenerate once per
non-streaming turn, and pre-flight adds one call per tool call. All fail
open when the decision model is off or over its token cap.

## Flags (all in `decision_model`, defaults from DECISION_DEFAULTS)

`pre_turn_batch_enabled`, `standalone_expansion_enabled`,
`temporal_order_enabled`, `shelf_route_decision_enabled`,
`recall_rerank_enabled`, `recall_min_relevant` (0.35),
`recall_candidate_k` (32), `recall_rerank_top_n` (0), `dedup_contradiction_sim`
(0.70), `temporal_timestamps_enabled`, `session_diversity_cap` (4),
`effort_routing_enabled`, `concise_max_tokens` (1024),
`draft_verify_enabled`, `tool_preflight_enabled`, `tool_risk_threshold` (2.0),
`dynamic_tool_loading_enabled`, `satisfaction_loop_enabled`,
`remember_supported_enabled`, `idle_hygiene_enabled`,
`selective_tool_scan_enabled`.

## A/B on /tank/Memory-Tests (not run by the implementing change)

Measured live during implementation (2026-12-17, read-only probes against the
running :8006 server - qwen4-35b-a3b-ud-q8_k_xl engine, arc-decide ONNX
loaded on CPU, 4 threads; old code, only the decision checkpoint probed):
one background `/v1/systemone` batch answered 26 canonical keys in 1,329 ms
(`cpu_ms` self-report); 5-level score refused 400; custom
`pref_recall`/`route_shelf`/`load_tool:` answered in 116 ms, route fits max
0.33 (< 0.5 -> global per law). No ground truth beyond the checkpoint's own
answers is claimed for these probes.

Not run, and why: the accuracy venue needs a restarted server on the new code
plus GPU generation (~1.5-2 h/arm); the offline retrieval venue needs the
venue store's Postgres cluster (down while the live server owns its own
store). Run after deploying, per leg, flipping one flag group at a time:

1. Baseline (all arc flags off): LME overall + per-category
   (single-session-user/assistant/preference, multi-session,
   temporal-reasoning, knowledge-update, abstention).
2. `+ pre_turn_batch + standalone_expansion + dedup_contradiction_sim`.
3. `+ recall_rerank + recall_min_relevant + session_diversity_cap +
   temporal_timestamps + shelf_route_decision`.
4. `+ effort_routing` (and draft_verify/tool_preflight): accuracy delta plus
   latency, output tokens, and prefix-cache hit rate from the server log.

Record `needs_retrieval` gate-out rate for preference/assistant categories at
leg 1 (ctx `pre_recall_gate` / `arc_pre_turn.pref_recall`).
