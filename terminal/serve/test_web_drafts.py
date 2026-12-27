"""The Monitor's Drafts card: server-lifetime weighted accepted/offered, one decimal, raw counts beside it;
per-request spark oldest first with null gaps, and no percent from totals that cannot give one."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "serve" / "web" / "app.js"
NODE = shutil.which("node")


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class WebDrafts(unittest.TestCase):
    def render(self, totals, requests, eng):
        app = APP.read_text(encoding="utf-8")
        self.assertTrue("function renderDrafts(" in app, "app.js must define a top-level renderDrafts(totals, requests, eng)")
        start = app.index("function renderDrafts(")
        block = app[start:app.index("\n}", start) + 2]
        script = ("const calls = {};\n"
                  "const setMetric = (key, value, unit, sub, why) => { calls.metric = {key, value, unit, sub, why}; };\n"
                  "const spark = (id, values, max) => { calls.spark = {id, values, max}; };\n"
                  "const fmt = (n, d = 0) => Number(n).toFixed(d);\n"
                  f"{block}\nrenderDrafts({json.dumps(totals)}, {json.dumps(requests)}, {json.dumps(eng)});\nconsole.log(JSON.stringify(calls));\n")
        done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_the_card_is_registered_and_called_from_the_monitor(self):
        app = APP.read_text(encoding="utf-8")
        self.assertTrue(re.search(r'key:\s*"drafts"', app), 'METRICS must register the "drafts" card')
        self.assertTrue("function renderDrafts(totals, requests, eng)" in app, "renderDrafts must be top-level with that signature")
        monitor = app[app.index("function renderMonitor("):]
        self.assertTrue("renderDrafts(totals, requests, eng)" in monitor[:monitor.index("\nfunction ")], "renderMonitor must call renderDrafts(totals, requests, eng)")

    def test_weighted_lifetime_rate_not_the_recent_requests(self):  # recent window sums/averages to 50%; lifetime is 90 of 100
        got = self.render({"drafts_accepted": 90, "drafts_offered": 100},
                          [{"drafts_accepted": 10, "drafts_offered": 10}, {"drafts_accepted": 0, "drafts_offered": 10}],
                          {"drafting": "mtp"})
        self.assertEqual(got["metric"]["key"], "drafts")
        self.assertEqual(got["metric"]["unit"], "%")
        self.assertEqual(got["metric"]["value"], "90.0")
        shown = re.findall(r"\d+", got["metric"]["sub"])
        self.assertIn("90", shown, "raw accepted count beside the rate")
        self.assertIn("100", shown, "raw offered count beside the rate")
        self.assertEqual(got["spark"], {"id": "sp-drafts", "values": [0, 100], "max": 100}, "oldest first, newest at the right")

    def test_zero_accepted_of_positive_offered_is_zero_percent(self):
        got = self.render({"drafts_accepted": 0, "drafts_offered": 5}, [{"drafts_accepted": 0, "drafts_offered": 5}], {"drafting": "mtp"})
        self.assertEqual(got["metric"]["value"], "0.0")
        self.assertEqual(got["spark"]["values"], [0], "0 accepted plots 0, not a gap")

    def test_totals_that_cannot_give_a_rate_have_no_percent(self):
        for totals in (None, {"drafts_offered": 10}, {"drafts_accepted": 11, "drafts_offered": 10},
                       {"drafts_accepted": -1, "drafts_offered": 1}, {"drafts_accepted": None, "drafts_offered": 5},
                       {"drafts_accepted": 0, "drafts_offered": 0}):
            with self.subTest(totals=totals):
                got = self.render(totals, [], {"drafting": "mtp"})
                self.assertEqual(got["metric"]["key"], "drafts")
                self.assertIsNone(got["metric"]["value"])
                self.assertEqual(got["spark"]["values"], [])

    def test_sparkline_gaps_and_order(self):  # newest first: 75%, 0 accepted, nothing offered, unreported, nothing reported
        requests = [{"drafts_accepted": 3, "drafts_offered": 4}, {"drafts_accepted": 0, "drafts_offered": 5},
                    {"drafts_accepted": 0, "drafts_offered": 0}, {"drafts_accepted": 1}, {}]
        got = self.render({"drafts_accepted": 30, "drafts_offered": 40}, requests, {"drafting": "mtp"})
        self.assertEqual(got["spark"], {"id": "sp-drafts", "values": [None, None, None, 0, 75], "max": 100})

    def test_ncx_off_says_off_but_positive_totals_still_show(self):
        off = {"nemochonk": {"drafting": {"on": False}}}
        got = self.render({"drafts_accepted": 0, "drafts_offered": 0}, [], off)
        self.assertIsNone(got["metric"]["value"])
        self.assertRegex(got["metric"]["sub"], r"(?i)\boff\b", "NCX drafting reported off must say off")
        got = self.render({"drafts_accepted": 1, "drafts_offered": 2}, [], off)
        self.assertEqual(got["metric"]["value"], "50.0", "lifetime totals persist even when the current drafter is off")
        got = self.render({"drafts_accepted": 0, "drafts_offered": 0}, [], {})
        self.assertIsNone(got["metric"]["value"])
        self.assertNotRegex(got["metric"]["sub"], r"(?i)\boff\b", "an engine that does not say is not reported as off")

    def test_loaded_dmtp5_wins_over_generic_off_before_the_first_proposal(self):
        eng = {"drafting": "off", "mtp": 1, "nemochonk": {"drafting": {"on": True}}}
        got = self.render({"drafts_accepted": 0, "drafts_offered": 0}, [], eng)
        self.assertIsNone(got["metric"]["value"])
        self.assertNotRegex(got["metric"]["sub"], r"(?i)\boff\b")
        self.assertEqual(self.render({"drafts_accepted": 2, "drafts_offered": 3}, [], eng)["metric"]["value"], "66.7")


if __name__ == "__main__":
    unittest.main()
