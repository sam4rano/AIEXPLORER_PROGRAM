import json
import tempfile
import unittest
from pathlib import Path

from finetuning.omnivoice_yoruba.build_data_config import DataConfigError, build_data_config


class BuildDataConfigTests(unittest.TestCase):
    def make_complete_chunk(self, root: Path, split: str, index: int, attempt_id: int = 123) -> None:
        token_split = "dev" if split == "val" else split
        attempt = root / "tokens" / token_split / f"chunk-{index:06d}" / f"attempt-{attempt_id}"
        attempt.mkdir(parents=True)
        tar = attempt / "audios" / "shard-000000.tar"
        jsonl = attempt / "txts" / "shard-000000.jsonl"
        tar.parent.mkdir()
        jsonl.parent.mkdir()
        tar.write_bytes(b"tar")
        jsonl.write_text('{"id":"one"}\n', encoding="utf-8")
        (attempt / "data.lst").write_text(f"{tar} {jsonl} 1 1.25\n", encoding="utf-8")
        (attempt / "SUCCESS").write_text("1 records\n", encoding="utf-8")
        chunk = root / "prepared" / "chunks" / split / f"chunk-{index:06d}.jsonl"
        chunk.parent.mkdir(parents=True, exist_ok=True)
        chunk.write_text('{"id":"one"}\n', encoding="utf-8")

    def setup_prepared(self, root: Path) -> Path:
        prepared = root / "prepared"
        prepared.mkdir()
        (prepared / "data_audit.json").write_text(json.dumps({
            "tokenization_chunks": {"train": 2, "val": 1},
        }), encoding="utf-8")
        self.make_complete_chunk(root, "train", 0)
        self.make_complete_chunk(root, "train", 1)
        self.make_complete_chunk(root, "val", 0)
        return prepared

    def test_builds_config_from_all_successful_train_and_dev_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = self.setup_prepared(root)
            output = root / "data_config.json"
            config = build_data_config(prepared, root / "tokens", output)
            self.assertEqual(len(config["train"][0]["manifest_path"]), 2)
            self.assertEqual(len(config["dev"][0]["manifest_path"]), 1)
            self.assertTrue(output.is_file())

    def test_refuses_to_build_when_a_chunk_is_incomplete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = self.setup_prepared(root)
            (root / "tokens/dev/chunk-000000/attempt-123/SUCCESS").unlink()
            with self.assertRaisesRegex(DataConfigError, "no successful tokenization"):
                build_data_config(prepared, root / "tokens", root / "data_config.json")

    def test_refuses_duplicate_successful_attempts_to_avoid_double_counting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = self.setup_prepared(root)
            self.make_complete_chunk(root, "train", 0, attempt_id=124)
            with self.assertRaisesRegex(DataConfigError, "multiple successful attempts"):
                build_data_config(prepared, root / "tokens", root / "data_config.json")

    def test_refuses_chunk_when_data_list_count_does_not_match_input_jsonl(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = self.setup_prepared(root)
            (prepared / "chunks/train/chunk-000000.jsonl").write_text(
                '{"id":"one"}\n{"id":"two"}\n', encoding="utf-8"
            )
            with self.assertRaisesRegex(DataConfigError, "expected 2 records, found 1"):
                build_data_config(prepared, root / "tokens", root / "data_config.json")

    def test_refuses_to_overwrite_existing_data_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared = self.setup_prepared(root)
            output = root / "data_config.json"
            output.write_text('{"old":true}\n', encoding="utf-8")
            with self.assertRaisesRegex(DataConfigError, "output already exists"):
                build_data_config(prepared, root / "tokens", output)


if __name__ == "__main__":
    unittest.main()
