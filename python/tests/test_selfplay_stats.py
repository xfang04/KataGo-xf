import csv
from pathlib import Path
import tempfile
import unittest

from selfplay.mix256.selfplay_stats import aggregate, parse, save_cycles

LOG = """Final games finished: 500
Final moves played: 100
Final data rows: 25
Final NN rows: 400
Final NN batches: 10
Final NN avg batch size: 40
Final NN cache hits: 100
Total games: 628
Total selfplay runtime (seconds): 2.5
"""


class Stats(unittest.TestCase):
    def test_totals(self):
        first = parse(LOG)
        other = parse(LOG.replace('2.5', '7.5').replace('batches: 10','batches: 40')
                      .replace('size: 40','size: 10'))
        stats = aggregate([first, other])
        self.assertEqual(stats['games'], 1000)
        self.assertEqual(stats['nn_eval_s'], 80)
        self.assertEqual(stats['nn_avg_batch'], 16)
        self.assertEqual(stats['nn_cache_pct'], 20)
        self.assertEqual(stats['data_rows_h'], 18000)

    def test_incomplete(self):
        for text in (LOG.split('Total selfplay')[0], LOG+LOG):
            with self.assertRaises(ValueError):
                parse(text)

    def test_backfill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root/'logs'/'test'
            log.mkdir(parents=True)
            (log/'cycle.log').write_text('0 Selfplay\n'+LOG+'10 Shuffle\n'+LOG)
            path = root/'cycles.csv'
            rows = [dict(cycle='test',games='500',moves='100',new_rows='25',rows_hour='9000')]
            save_cycles(path,rows)
            with path.open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['nn_rows'], '400')
            self.assertEqual(row['rows_hour'], '9000')
            self.assertEqual(float(row['data_rows_h']), 36000)
