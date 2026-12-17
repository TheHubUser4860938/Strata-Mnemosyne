#!/usr/bin/env bash
# Memory-curation cron entry: the PRESSURE-DRIVEN sweep (the Letta/MemGPT sleep-time pattern -
# the store speaks before the wall, and a background pass consolidates instead of the queue
# silently growing).  Cheap by design: it asks the server two numbers; when neither is hot it
# exits without touching the engine at all.
#
#   pressure  - the store sits at >=80% of its max_memories budget (GET /memory "pressure")
#   pending   - journaled-but-uncurated turns; more than a handful means the loop fell behind
#
# The sweep itself is idle-gated (curate_loop --sweep waits for quiet slots), so a cron tick
# that lands mid-thought never steals engine time from a live answer.
#
# Install on THIS dev box (no cron daemon - systemd user timer, every 30 min):
#   units at ~/.config/systemd/user/strata-sweep.{service,timer} - INSTALLED + ENABLED
#   2026-10-12 (first tick drained 11 pending turns -> 13 FILL, queue 0).  The unit also sets
#   Environment=STRATA_USER_NAME=<name>: a real name classifies USR best and does not belong in git.
#   Check: systemctl --user list-timers strata-sweep.timer ; force: systemctl --user start strata-sweep.service ;
#   remove: systemctl --user disable --now strata-sweep.timer
# Install where cron DOES exist (every 30 min, mail-quiet):
#   (crontab -l 2>/dev/null | grep -v sweep_cron.sh; \
#    echo '*/30 * * * * ~/Projects/Strata-Mnemosyne/tools/sweep_cron.sh >> ~/Projects/Strata-Mnemosyne/tools/state/cron.log 2>&1') | crontab -
# Remove: crontab -l | grep -v sweep_cron.sh | crontab -
set -u
cd "$(dirname "$0")/.."
# ONE store, ONE port (item 28+29): :8006 is the live server since 2026-12-15, and every
# step is handed $STORE_DIR/$URL explicitly (STRATA_STORE/STRATA_URL exported for the
# children that read env defaults) - the tools' own frozen-snapshot defaults never apply.
URL=${STRATA_URL:-http://127.0.0.1:8006}
export STRATA_URL="$URL"
PENDING_MAX=${PENDING_MAX:-5}
STORE_DIR=${STRATA_STORE:-${STRATA_STORE_DIR:-/tank/store/memory-eval}}
export STRATA_STORE="$STORE_DIR"

nums=$(curl -sf --max-time 5 "$URL/memory" 2>/dev/null | python3 -c \
  'import json,sys; s=json.load(sys.stdin)["stats"]; print(int(bool(s.get("pressure"))), s["turns_pending"])' 2>/dev/null) \
  || exit 0   # server down or memory off: nothing to do, no cron mail
read -r pressure pending <<<"$nums"

# MEM/CAT index cartridges (Phase 1, 2026-10-24): keep the browse map's labels fresh each tick.
# SQL reads + API writes only - no engine touch, no embedder; --quiet prints only when a shelf's
# WORDS actually moved, and "|| true" means the catalog never fails a sweep tick. Reads attach
# the store directly, writes ride $URL - the m2 pattern, live-server caches included.
.venv/bin/python tools/m4_catalog.py --apply --quiet --db "$STORE_DIR" --url "$URL" >> tools/state/cron.log 2>&1 || true

# The S3 re-mint window (2026-10-25): stale carts catch up HERE, never on a request path (the
# staleness law). The scan is one SQL attach; a remint rides the API and costs one engine seed
# per stale cart - rare by construction (an idle ledger prints nothing). --quiet per the m4 law;
# "|| true": the window never fails a sweep tick. Venue days freeze this timer with the sweep.
.venv/bin/python tools/m8_remint.py --apply --quiet --db "$STORE_DIR" --url "$URL" >> tools/state/cron.log 2>&1 || true

if [ "${pressure:-0}" = "1" ] || [ "${pending:-0}" -gt "$PENDING_MAX" ]; then
    echo "$(date '+%F %T') sweep: pressure=$pressure pending=$pending"
    # VENV python, not bare python3: the system interpreter has no psycopg (measured
    # 2026-10-16), so the PG processed-marking crashes under it - turns stay pending and get
    # re-curated, the exact duplication amplifier the venue day filed as a law.
    # Audit 09 finding 5 (Grok, 2026-10-18): cross-process exclusion. systemd serializes the
    # TIMER path (a unit does not double-start while active), but a manual curate_loop run (a
    # bench!) or the crontab install above can still overlap a tick: both drain the same
    # processed=0 set and store twice. flock -n: the loser skips this tick (sentinel rc 9) and
    # the next tick picks the queue up. Mark-at-end stays as designed crash-recovery - a dead
    # sweep leaves turns pending on purpose, and the PHASE 4 write-time guard folds the
    # re-curation into the existing rows instead of doubling them (measured: the 57-row
    # username policy is what lands WITHOUT that guard).
    flock -n -E 9 tools/state/sweep.lock \
        .venv/bin/python tools/curate_loop.py --sweep --batches 2 --idle-window 90 --tag cron \
        --url "$URL" \
        --clerk-batch 8 --graphify --graphify-threshold 48 --pages 6 >> tools/state/cron.log 2>&1
# THE SHELVING QUEUE (2026-11-24, Phase 4). The clerk files every fact the keyword map cannot
# name, and it used to cost ONE decode per fact. Measured on the label panel over 40
# harvest-written facts, two identical asks each: the single arm agrees with itself 0.88 of the
# time in 80 calls and leaves 20% wild; the batch-of-8 arm agrees 0.68 in 10 calls and leaves 7%
# wild. Eight times cheaper, and it FILES more — a model handed a list commits where a model
# handed one fact shrugs. The harvest asks once per fact, so self-agreement is a proxy for label
# quality, not the row's own good: the queue ships at 8, and the venue day prices the shelf
# against recall. tools/m4_labelpanel.py --batch 8 is the instrument.
# THE GRAPH DRAIN (2026-11-24): the harvest has noted new fact ids into
# <store>/strata-graphify/pending.json since 2026-11-15, and NOTHING on the timer read them —
# 612 rows sat queued on 2026-11-23 behind a 53-minute manual pass that covered 1,183 of 3,819
# facts (31%). The pass is decode-bound at 273 output tokens per fact (measured: 323,288 out for
# 1,183 facts at ~90 tok/s), so a merge pass over a 48-fact queue is ~3 minutes of GPU in the
# idle window, against one 53-minute sweep every few days. The threshold is the batch: below it a
# pass pays its fixed costs (corpus write, cluster, export) for too few rows to notice.
# 2026-11-13 gate experiment: 240 -> 90 s of engine silence. One variable; the two numbers that
# move against each other are facts filed per hour (this log) and REUSED tokens per request
# (strata-heretic-iq4_nl.log). Baseline 2026-11-13: 240 s, median said->written 6.92 h, 14 of 22
# requests reusing. Prediction on the record: reuse falls by more than the harvest rises.
    rc=$?
    if [ "$rc" = 9 ]; then
        echo "$(date '+%F %T') sweep skipped: lock held by a live sweep"
    elif [ "$rc" != 0 ]; then
        echo "$(date '+%F %T') sweep failed rc=$rc"
    fi
else
    echo "$(date '+%F %T') idle: pending=$pending"
fi
