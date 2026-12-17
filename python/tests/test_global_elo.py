import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from selfplay.global_elo import archived_gates, config, fit, plan, refresh, score_sgfs


def chain(n):
    return [dict(candidate=str(i), baseline=str(i-1) if i > 1 else "random",
                 score=60, total=100, won=True) for i in range(1, n+1)]


class RatingsTest(unittest.TestCase):
    def test_tree_and_cycle(self):
        gates = chain(3)
        tree = fit(gates, [])
        self.assertAlmostEqual(tree["3"]["bt"], 1200*math.log10(1.5), places=2)
        loop = fit(gates, [dict(candidate="3", baseline="1", score=50, total=100)])
        self.assertLess(loop["3"]["bt"], tree["3"]["bt"])
        self.assertLess(loop["3"]["margin95"], tree["3"]["margin95"])

    def test_sweeps_and_rejected_leaf(self):
        gates = chain(2)
        gates[0]["score"] = 100
        before = fit(gates, [])
        gates.append(dict(candidate="fail", baseline="2", score=0, total=100, won=False))
        after = fit(gates, [])
        self.assertEqual(after["2"], before["2"])
        self.assertTrue(math.isfinite(after["fail"]["bt"]))

    def test_schedule(self):
        pool = [dict(name="weak", elo=483), dict(name="next", elo=804)]
        self.assertEqual(list(plan(chain(4), 19, pool, [], {})), [])
        self.assertEqual([j["baseline"] for j in plan(chain(5), 19, pool, [], {})], ["3"])
        self.assertEqual([j["baseline"] for j in plan(chain(20), 20, pool, [], {})],
                         ["18", "15", "10", "weak"])
        gates = chain(5) + [dict(candidate="rejected", won=False)]
        prev = [dict(candidate="5", anchor=pool[0], baseline="weak", score=24, total=48)]
        ratings = {"5": {"bt": 300}}
        self.assertEqual(list(plan(gates, 25, pool, prev, ratings)), [])
        prev[0]["score"] = 48
        self.assertEqual(next(plan(gates, 25, pool, prev, ratings))["baseline"], "next")

    def test_two_candidates_in_last_cycle(self):
        for first, second in [(True, False), (True, True), (False, True), (False, False)]:
            with self.subTest(first=first, second=second), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                out = base/"global_elo"
                out.mkdir()
                gates = chain(6)
                for gate, won in zip(gates[4:], (first, second)):
                    gate.update(won=won, score=60 if won else 40)
                if not first:
                    gates[-1]["baseline"] = "4"
                for gate in gates:
                    gate["candidate_elo"] = 100
                log = base/"logs/c5"
                log.mkdir(parents=True)
                (log/"gates.json").write_text(json.dumps(gates[4:]))
                (base/"cycles.csv").write_text(
                    "cycle,candidate,exports,delta_samples,delta_elo\n" +
                    "".join(f"c{i},{i},1,400000,100\n" for i in range(1, 5)) +
                    "c5,6,2,500000,0\n")
                # A subsequent, unarchived gate must not enter the ratings.
                refresh(base, out, SimpleNamespace(external=base, play=False),
                        lambda _: (gates + [dict(candidate="7")], {}))
                data = json.loads((out/"ratings.json").read_text())
                self.assertEqual(data["accepted"], "6" if second else "5" if first else "4")
                self.assertEqual(data["passes"], 4 + first + second)
                self.assertEqual(set(data["ratings"]), {"random", "1", "2", "3", "4", "5", "6"})
                jobs = json.loads((out/"planned.json").read_text())
                self.assertEqual([j["candidate"] for j in jobs], ["5"] if first else ["6"] if second else [])
                self.assertEqual(list(plan(gates, 6, [], [], {}, new_gates=0)), [])

    def test_multi_export_requires_complete_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            log = base/"logs/c1"
            log.mkdir(parents=True)
            rows = [dict(cycle="c1", candidate="2", exports="2")]
            gates = chain(2)
            with self.assertRaises(FileNotFoundError):
                archived_gates(base, rows, gates)
            for details in (gates[:1], gates[::-1], [gates[1]]*2):
                (log/"gates.json").write_text(json.dumps(details))
                with self.assertRaises(ValueError):
                    archived_gates(base, rows, gates)
            (log/"gates.json").write_text(json.dumps(gates))
            with self.assertRaises(ValueError):
                archived_gates(base, rows, gates[1:])

    def test_match(self):
        cfg = config("numGameThreads = 128\nnumGamesPerGating = 200\nmaxVisits = 150", "a", "b", 48)
        self.assertIn("numGamesTotal = 48", cfg)
        self.assertIn("maxVisits = 150", cfg)
        self.assertNotIn("numGamesPerGating", cfg)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/"test.sgfs").write_text("(;PB[A]PW[B]RE[B+R];B[aa])\n(;PB[B]PW[A]RE[0])\n")
            self.assertEqual(score_sgfs(d, "A", "B", 2), 1.5)
            with self.assertRaises(ValueError):
                score_sgfs(d, "A", "B", 4)
