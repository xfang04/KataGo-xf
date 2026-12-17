import tempfile
import unittest
from pathlib import Path

from dashboard.replay import positions, sample


class ReplayTests(unittest.TestCase):
    def test_capture_setup_pass_and_suicide(self):
        frames = list(positions(7, [('W','aa'),('B','ab')], [('B','ba'),('W','')]))
        self.assertEqual(frames[0][0], 'W')
        self.assertEqual(frames[1][:2], '.B')
        self.assertEqual(frames[1], frames[2])
        setup = [('B','aa'),('W','ab'),('W','bb'),('W','ca')]
        self.assertEqual(list(positions(7, setup, [('B','ba')]))[-1][:3], '..W')

    def test_current_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base/'logs/current'
            folder.mkdir(parents=True)
            (base/'current').write_text(str(folder))
            sgfs = base/'selfplay/model/sgfs'
            sgfs.mkdir(parents=True)
            def line(uid, n, size=19):
                root = f'(;SZ[{size}]PB[m]PW[m]KM[7]RE[0]RU[scoreAREA]AB[ba][ab]C[gameHash={uid}]'
                return root + ';W[]'*n + ')\n'
            old = sgfs/'old.sgfs'
            old.write_text(line('D', 300))
            (folder/'sgfs.before').write_text(str(old)+'\n')
            current = sgfs/'current.sgfs'
            current.write_text(line('B', 110, 13)+line('A', 99)+line('C', 290).strip())
            self.assertFalse(sample(base)['pool'])
            self.assertEqual(sample(base, False)['uid'], 'B')
            current.write_text(line('A', 110)+line('B', 140))
            (folder/'selfplay.sgf.path').write_text(str(current))
            choice = sample(base, previous='A')
            self.assertEqual(choice['uid'], 'B')
            self.assertEqual(choice['frames'][0][1], 'B')
            self.assertEqual(choice['frames'][0][19], 'B')
            self.assertEqual(choice['sgf'], line('B',140).strip())
