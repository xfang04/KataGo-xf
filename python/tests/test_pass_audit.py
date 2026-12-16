from pathlib import Path
import tempfile
import unittest

from selfplay.pass_audit import audit, parse, summarize


class PassAuditTest(unittest.TestCase):
    sgf = ("(;SZ[19]PB[new]PW[old]KM[0]RU[koSIMPLEscoreTERRITORYtaxNONEsui0]"
           "RE[0]C[gameHash=FF];B[];W[];B[];W[];B[];W[])")

    def test_empty_and_color(self):
        a = parse(self.sgf, "new")
        self.assertTrue(a["empty"])
        self.assertEqual(a["length"], 6)
        self.assertEqual(a["initiator"], "candidate")
        self.assertEqual(a["score"], 0.5)
        self.assertEqual(parse(self.sgf, "old")["initiator"], "baseline")
        self.assertFalse(parse(self.sgf.replace("SZ[19]", "SZ[19]AB[bb]"), None)["empty"])

    def test_threshold_and_result(self):
        line = self.sgf.replace("RE[0]", "RE[W+R]").split(";B[]")[0]
        a = parse(line + ";B[bb];W[aa]" * 24 + ";B[];W[])", "old")
        b = parse(line + ";B[bb];W[aa]" * 26 + ")", "old")
        t = summarize([a, b])
        self.assertEqual(t["le50"], 1)
        self.assertEqual(t["short"]["points"], 1)
        self.assertEqual(t["long"]["first"]["none"], 1)

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"games.sgfs"
            path.write_text(self.sgf+"\n"+self.sgf+"\n")
            with self.assertRaises(ValueError):
                audit([path], "new")
