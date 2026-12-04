# persona/ — the standing texts

Clio's prompt is assembled from six static files, all of them in this
folder; `memory.soul` names `persona/soul.md` and `memory.cartridges.files` names
the other five:

| file                | role                    | on git                        |
|---------------------|-------------------------|-------------------------------|
| `soul.md`           | who I am                | box-local, from `.example`    |
| `agent.md`          | how I work              | box-local, from `.example`    |
| `skill.md`          | what I can do           | box-local, from `.example`    |
| `user.md`           | who the user is         | box-local, from `.example`    |
| `always.md`         | the map of this box     | box-local, from `.example`    |
| `owner-voice.md`    | how the user writes     | box-local, written on the box |

The law the split serves: **personal data never enters git** (the housekeeping
law in `agent.md`). Each box keeps its own six files; git carries one `.example`
template per file, written for "the user" rather than for one person. A template
changes when a default is worth shipping; a box's copy changes whenever the work
does. A missing file is announced when the cartridge builds and skipped — the
cart stands without it.

All of it is static on purpose: the tier-2 cartridge names itself by a content
hash of these bytes, so it rotates only when a hand edits a file. Daily life
writes zero. If a fact changes every day, it belongs in the store, not here.

## First use

Human or agent, the same five steps.

1. **Copy the templates up.** In this folder:

   ```sh
   for f in soul agent skill user always; do cp -n $f.md.example $f.md; done
   ```

   `-n` keeps an existing box copy, so the loop is safe to re-run.

2. **Fill in the two that are box-shaped.** `user.md` takes the person: display
   name, role, how they work, what they value, the hard rules. `always.md` takes
   the machine: server address and port, the served model, the repo and branch,
   the store, the slot vault, the bench records, the journal path, the standing
   cart. Keep both under about 400 words: every word rides every prompt. No
   secrets — the text is model-visible and log-adjacent.

3. **Leave the three defaults alone the first time.** `soul.md`, `agent.md` and
   `skill.md` ship usable. Edit them for taste once the box is running, not
   before, so the first measurement has a baseline.

4. **Tell the loader what stands.** In the run config, `memory.soul` names
   `persona/soul.md` and `memory.cartridges.files` lists the six in prompt order.
   The server's working directory is the repo root, so a bare `persona/soul.md`
   resolves there; `memory.soul` resolves against the source tree
   (`dirname(dirname(serve/memory.py))`), and both routes land on the same folder.
   A missing entry is announced and skipped, so a partial set still boots.

5. **Write the voice file when there is one.** `owner-voice.md` has no template:
   it is built from the user's own posts, replies and comments, with its coverage
   ledger at the bottom saying what was read and what was not. Add it to
   `memory.cartridges.files` when it exists.

A persona edit needs no reboot. `Cartridge.ensure()` runs on the request path, so
the next request re-seeds the cart and restores slot 0. One rotation costs one
cold prefill: measured on a 125B/6B-activated MoE at a 524,288 window, 72,230
tokens in 26.0 seconds, and the turn after reuses 75,004 of 75,354. The set is
~38 KB, so it is worth keeping short: `soul.md` ~20 KB, `agent.md` ~14 KB,
`skill.md` ~3 KB, and the box's two files at 400 words each.
