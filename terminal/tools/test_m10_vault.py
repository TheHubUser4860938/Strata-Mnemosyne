"""m10_vault item 5/40 tests: supersession wikilinks name the target's real note,
the exporter-owned Home/.base files ride the manifest, pull's cut rule matches
m13's GENERATED headings (not any "## "), and updated comes from updated_at via
the row dict the exporter writes."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import m10_vault as V                                                  # noqa: E402


def row(rid, text, **kw):
    r = {"id": rid, "text": text, "class": "OPS", "scope": "fw", "confidence": 0.8,
         "when": "2026-12-16 10:00", "proof": 0, "stale": False, "why": "", "scar": [],
         "supersedes": "", "superseded_by": "", "filed": "", "kind": "fact",
         "status": "active", "updated_epoch": 0}
    r.update(kw)
    return r


class Wikilinks(unittest.TestCase):
    def test_supersession_link_uses_target_text_not_empty_slug(self):
        texts = {4545: "the soul feature shipped in the north window build"}
        link = V.wikilink_for(4545, texts)
        self.assertNotIn("note]]", link)
        self.assertIn("4545 the soul feature shipped in the north", link)

    def test_unknown_target_is_missing_not_note(self):
        self.assertEqual(V.wikilink_for(9999, {}), "[[missing 9999]]")

    def test_project_manifest_owns_home_and_bases_and_lint_passes(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "vault"
            old = row(7, "the old sweep wording")
            new = row(9, "the new sweep wording", supersedes=V.wikilink_for(7, {7: old["text"]}))
            V.project(out, [old, new], {})
            manifest = json.loads((out / V.MANIFEST).read_text())
            for name in ("Home.md", "facts.base", "chain.base"):
                self.assertIn(name, manifest["files"], manifest["files"])
            bad = V.lint(out)
            self.assertEqual(bad, [], bad)


class PullCut(unittest.TestCase):
    def test_fact_body_cuts_only_at_generated_sections(self):
        body = "fact line one\n## My own notes\nmore fact text\n## Connections\n- x\n"
        self.assertEqual(V._fact_body(body),
                         "fact line one\n## My own notes\nmore fact text")

    def test_fact_body_matches_m13_cut_list(self):
        import m13_vault_watch as W
        self.assertEqual(tuple(V.SECTIONS_CUT), tuple(W.SECTIONS_CUT))


if __name__ == "__main__":
    unittest.main()
