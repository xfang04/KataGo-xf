import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]/"selfplay"


class Budget(unittest.TestCase):
    def test_cycle(self):
        for count in (0, 1, 2, 3):
            with self.subTest(exports=count), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                snap = base/"stage-0"
                for folder in ("logs", "gatekeepersgf", "selfplay", "stage-0/bin", "modelstobetested"):
                    (base/folder).mkdir(parents=True)
                (base/"snapshot.path").write_text(str(snap))
                (base/"a02.json").touch()
                shutil.copy(ROOT/"mix256/train_budget.sh", base)
                for name in ("list_by_mtime.py", "export_model_for_selfplay.sh"):
                    shutil.copy(ROOT/name, snap)

                def stub(name, body):
                    file = snap/name
                    file.write_text("#!/bin/bash\nset -eu\n"+body)
                    file.chmod(0o755)

                stub("bin/katago", """
if [[ $1 == selfplay ]]; then
    touch ../selfplay/test.sgfs
else
    files=(../modelstobetested/*)
    test "${#files[@]}" = 1
    basename "${files[0]}" >> ../order
    mv "${files[0]}" ../models/
fi
""")
                stub("shuffle.sh", 'echo "$@" > ../shuffle_args')
                stub("train.sh", """
echo "$@" > ../args
for ((i=1;i<=COUNT;i++)); do
    dir="../torchmodels_toexport/model$i"
    mkdir -p "$dir"
    touch "$dir/model.ckpt"
done
""")
                stub("bin/sleep", "true")
                (snap/"export_model_pytorch.py").write_text(
                    "import pathlib, sys\n(pathlib.Path(sys.argv[sys.argv.index('-export-dir')+1])/'model.bin').touch()")
                (snap/"clean_checkpoint.py").touch()
                env = dict(os.environ, KATAGO_BASEDIR=tmp, COUNT=str(count),
                           PATH=str(snap/"bin")+":"+os.environ["PATH"])
                result = subprocess.run(["bash", ROOT/"mix256/cycle.sh"], env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn("-approx-rows-per-out-file 70000", (base/"shuffle_args").read_text())
                args = (base/"args").read_text()
                for arg in ("-samples-per-epoch 100000", "-max-train-bucket-size 500000",
                            "-max-train-bucket-per-new-data 8", "-swa-period-samples 80000",
                            "-swa-scale 8", "-allow-partial-final-epoch",
                            "-epochs-per-export 2", "-lr-scale-auto2 0.75", "-no-repeat-files",
                            "-use-bf16", "-use-aurora", "-wd-floor-frac 0.05"):
                    self.assertIn(arg, args)
                self.assertEqual([arg for arg in args.split() if arg.startswith("-lr-")],
                                 ["-lr-scale-auto2"])
                self.assertNotIn("-no-lr-warmup", args)
                self.assertNotIn("-max-epochs-this-instance", args)
                self.assertNotIn("-initial-train-bucket-level", args)
                order = base/"order"
                self.assertEqual(order.read_text().splitlines() if order.exists() else [],
                                 [f"model{i+1}" for i in range(count)])
