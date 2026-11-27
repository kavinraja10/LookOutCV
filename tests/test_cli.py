import contextlib
import io
import json
import os
import sqlite3
import tempfile
import unittest

from look_out_cv import ClassificationLogger
from look_out_cv.cli import main


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestCli(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.logs_dir = os.path.join(self._tmp.name, "logs")
        logger = ClassificationLogger("m", logs_dir=self.logs_dir, buffer_size=2)
        for i in range(4):
            logger.log_prediction(image_name=f"{i}.jpg", pred_class="cat", confidence=0.5)

    def tearDown(self):
        self._tmp.cleanup()

    def test_sqlite_export_is_incremental(self):
        db = os.path.join(self._tmp.name, "out.db")
        code, out, _ = run("export", "m", "--to", f"sqlite:///{db}", "--logs-dir", self.logs_dir)
        self.assertEqual(code, 0)
        self.assertIn("rows sent=4", out)

        _, out, _ = run("export", "m", "--to", f"sqlite:///{db}", "--logs-dir", self.logs_dir)
        self.assertIn("No new segments", out)

        conn = sqlite3.connect(db)
        try:
            rows = conn.execute("SELECT confidence, typeof(confidence) FROM cv_logs").fetchall()
        finally:
            conn.close()
        self.assertEqual(rows, [(0.5, "real")] * 4)

    def test_jsonl_keeps_stdout_clean(self):
        code, out, err = run("export", "m", "--to", "jsonl", "--logs-dir", self.logs_dir)
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertIn("rows sent=4", err)

    def test_prune_after_ack_moves_segments(self):
        model_dir = os.path.join(self.logs_dir, "m")
        run("export", "m", "--to", "jsonl", "--logs-dir", self.logs_dir, "--prune-after-ack")
        live = [f for f in os.listdir(model_dir) if f.endswith(".parquet")]
        self.assertEqual(live, [])
        self.assertEqual(len(os.listdir(os.path.join(model_dir, "archive"))), 2)

    def test_unknown_destination(self):
        code, _, err = run("export", "m", "--to", "ftp://x", "--logs-dir", self.logs_dir)
        self.assertEqual(code, 2)
        self.assertIn("Unsupported destination", err)

    def test_inspect(self):
        code, out, _ = run("inspect", "m", "--logs-dir", self.logs_dir)
        self.assertEqual(code, 0)
        self.assertIn("segments=2 rows=4", out)
        self.assertNotIn("min_ts=None", out)


if __name__ == "__main__":
    unittest.main()
