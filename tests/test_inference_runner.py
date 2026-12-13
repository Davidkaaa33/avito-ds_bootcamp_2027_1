import importlib.util
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "leaderboard_fusion" / "run_public_qwen4b_inference.py"
SPEC = importlib.util.spec_from_file_location("public_qwen_runner", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = RUNNER
SPEC.loader.exec_module(RUNNER)


class EnsureDataTests(unittest.TestCase):
    def test_extracts_exact_splits_from_nested_zip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "dataset.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                for split in ("train", "val", "test"):
                    bundle.writestr(f"release/{split}.csv", f"chat_id,{split}\n1,ok\n")

            output = RUNNER.ensure_data(
                type("Args", (), {"data_dir": None, "archive": archive})(),
                root / "work",
            )

            for split in ("train", "val", "test"):
                self.assertEqual((output / f"{split}.csv").read_text(), f"chat_id,{split}\n1,ok\n")

    def test_rejects_duplicate_split_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "duplicate.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("a/train.csv", "id\n")
                bundle.writestr("b/train.csv", "id\n")
                bundle.writestr("val.csv", "id\n")
                bundle.writestr("test.csv", "id\n")

            with self.assertRaisesRegex(SystemExit, "Expected exactly one train.csv"):
                RUNNER.ensure_data(
                    type("Args", (), {"data_dir": None, "archive": archive})(),
                    root / "work",
                )

    def test_data_directory_requires_all_three_splits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "train.csv").write_text("id\n")
            (root / "val.csv").write_text("id\n")

            with self.assertRaisesRegex(SystemExit, "Missing CSV files"):
                RUNNER.ensure_data(
                    type("Args", (), {"data_dir": root, "archive": None})(),
                    root / "work",
                )


class StackPreparationTests(unittest.TestCase):
    def test_zero_stack_lengths_follow_candidate_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            upstream = root / "upstream"
            data = root / "data"
            output = root / "stack"
            upstream.mkdir()
            data.mkdir()
            (data / "val.csv").write_text("placeholder\n")
            (data / "test.csv").write_text("placeholder\n")
            (upstream / "solution.py").write_text(
                "def read_chats(path, labelled):\n"
                "    return [[1, 2], [3]] if path.name == 'val.csv' else [[4]]\n"
                "def candidate_items(chat):\n"
                "    return chat\n",
                encoding="utf-8",
            )

            previous = sys.modules.pop("solution", None)
            try:
                RUNNER.make_zero_stack(upstream, data, output)
            finally:
                sys.modules.pop("solution", None)
                if previous is not None:
                    sys.modules["solution"] = previous
                if str(upstream) in sys.path:
                    sys.path.remove(str(upstream))

            val_scores = np.load(output / "val.npy")
            test_scores = np.load(output / "test.npy")
            self.assertEqual(val_scores.shape, (3,))
            self.assertEqual(test_scores.shape, (1,))
            self.assertTrue(np.all(val_scores == 0))
            self.assertTrue(np.all(test_scores == 0))
            self.assertEqual(val_scores.dtype, np.float32)

    def test_score_fold_reuses_matching_completed_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            np.save(run_dir / "val.npy", np.zeros(2, dtype=np.float32))
            np.save(run_dir / "test.npy", np.zeros(3, dtype=np.float32))
            (run_dir / "args.json").write_text(
                json.dumps({"adapter": RUNNER.ADAPTERS[0], "skip_train": True}),
                encoding="utf-8",
            )
            RUNNER.score_fold(
                Path(temporary), Path(temporary), run_dir,
                RUNNER.ADAPTERS[0], 0, False, 4,
            )


if __name__ == "__main__":
    unittest.main()
