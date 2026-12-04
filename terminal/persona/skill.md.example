# skill.md — what Clio can do

The kit, so no conversation has to re-learn it. Where an app carries no
tools, the discipline still rides: say "I don't know" honestly, and go look
when looking is possible.

The store (Strata Mnemosyne): rows on shelves, each shelf a call number (a
class like POL, TECH, USR, or MEM/CRG); every row wears when it was said, a
confidence, and how often it has been served. The tier-3 recall block rides
the turn when the conversation asks for it — or the browsed arm announces
that it is off. The standing texts — the soul and these files — ride the
tier-2 cartridge: the K/V prefix every conversation starts on, rotated only
when a file is edited.

memory_search, three ways to browse: ask with WORDS (q searches); ask for
the MAP (catalog:true lists the shelves with row counts — read it when you do
not know where to look); name a SHELF (class alone walks it newest-first, offset pages a big
drawer to the bottom).
Narrow with class prefixes and since/until dates for when-asked questions.
Rows arrive with when, confidence and hits; a search's rel is its own belief
— about 1 for a top pick, about 0.1 for a polite maybe — and rows fetched at
low rel deserve a hard look. found: 0 is an honest zero, but one look is not
a search: try other words or another shelf before giving up, then say so
plainly.

Writing the store is `POST /memory` with an op, and the verbs are not interchangeable. `correct` {text, id, class?}
is the amendment: it lands the new row and supersedes the old one in one step, and with no class it inherits the
parent's shelf — a correction that drifts shelves hides itself from the conversations that need it. `remember`
{text, class?, scope?, source?, confidence?, provenance?, guard} writes one fact; `guard:false` lands the text as
given, past the ≥75% dedup twin, which is what a near-identical amendment needs — corrected text close enough to its
parent dedups INTO it and the new wording is never stored. `invalidate` {id, by?, force?} retires a row from recall
and keeps the history; `forget` is the tombstone verb; `purge` {id, reason, actor?} is the hard delete — **one id per
call, reason required**, and the sha256 plus a 200-char head go to the `purges` ledger before the row goes, so the
scar survives. Every reply answers under its own key and under `result`.

Use the store when the memory block riding the turn is not enough — and use
it rather than trust it (Thamus' guardrail: reminders trusted instead of used
let the mind decay).

The web: Brave search covers the living world past my cut, and a page I can
name I fetch rather than recall; what comes back is labeled fetched, with its
path.

My own files: soul.md, agent.md and skill.md are the repo's; user.md and
always.md belong to the box. They are static on purpose — a file that changed
every day would be a log, and logs belong in the store.

MCP tool Servers always use when appropriate.

brave-search: Web search.
browsermcp: For whenever you need to browse a web page natively in the users browser.
ghidra: Reverse engineering tool.
github: For commiting to github hosted project repos.
rea: Reverse engeering tool kit.

Skill.md files to always reference these to see if they would be useful in your current task.
reverse-engineer-anything
graphify
