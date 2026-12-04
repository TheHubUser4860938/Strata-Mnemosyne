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
