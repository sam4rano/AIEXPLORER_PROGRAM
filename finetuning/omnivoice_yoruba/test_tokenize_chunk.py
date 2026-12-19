import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from finetuning.omnivoice_yoruba.tokenize_chunk import TokenizeError, _validate_output, tokenize_chunk


class TokenizeChunkTests(unittest.TestCase):
    def setup_inputs(self, root: Path) -> tuple[Path, Path]:
        prepared = root / "prepared"
        chunk = prepared / "chunks/train/chunk-000000.jsonl"
        chunk.parent.mkdir(parents=True)
        rows = [
            {"id": "a", "audio_path": "/data/a.wav", "text": "Ọ̀rọ̀ àdánwò", "language_id": "yo",
             "emotion": "HAPPY", "instruct": "Speak happily."},
            {"id": "b", "audio_path": "/data/b.wav", "text": "Ẹ kú", "language_id": "yo",
             "emotion": "PROFESSIONAL", "instruct": "Speak neutrally."},
        ]
        chunk.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        omni = root / "OmniVoice"
        (omni / "omnivoice/scripts").mkdir(parents=True)
        (omni / "omnivoice/scripts/extract_audio_tokens.py").write_text("", encoding="utf-8")
        return prepared, omni

    def fake_extractor(self, expected_count: int, preserve_conditioning: bool = True):
        def run(command, cwd, check):
            args = dict(zip(command, command[1:]))
            input_path = Path(args["--input_jsonl"])
            tar_pattern = Path(args["--tar_output_pattern"])
            jsonl_pattern = Path(args["--jsonl_output_pattern"])
            tar = Path(str(tar_pattern).replace("%06d", "000000"))
            jsonl = Path(str(jsonl_pattern).replace("%06d", "000000"))
            tar.parent.mkdir(parents=True)
            jsonl.parent.mkdir(parents=True)
            tar.write_bytes(b"tar")
            input_rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
            if preserve_conditioning:
                jsonl.write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in input_rows),
                    encoding="utf-8",
                )
            else:
                jsonl.write_text(
                    "".join(json.dumps({"id": row["id"]}) + "\n" for row in input_rows),
                    encoding="utf-8",
                )
            data_list = tar.parent.parent / "data.lst"
            data_list.write_text(f"{tar} {jsonl} {expected_count} 1.5\n", encoding="utf-8")
            (data_list.parent / "errors.jsonl").write_text("", encoding="utf-8")
            return type("Result", (), {"returncode": 0})()
        return run

    def test_creates_success_marker_after_all_chunk_records_tokenize(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, omni = self.setup_inputs(root)
            with patch("finetuning.omnivoice_yoruba.tokenize_chunk.subprocess.run", self.fake_extractor(2)):
                result = tokenize_chunk(prepared, root / "tokens", omni, "train", 0, "job-1")
            self.assertTrue((result / "SUCCESS").is_file())
            self.assertIn('"min_num_shards": 1', (result / "invocation.json").read_text())
            metadata = [json.loads(line) for line in (result / "txts/shard-000000.jsonl").read_text().splitlines()]
            self.assertEqual([row["instruct"] for row in metadata], ["Speak happily.", "Speak neutrally."])

    def test_reuses_only_one_previous_successful_attempt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, omni = self.setup_inputs(root)
            with patch("finetuning.omnivoice_yoruba.tokenize_chunk.subprocess.run", self.fake_extractor(2)):
                first = tokenize_chunk(prepared, root / "tokens", omni, "train", 0, "job-1")
                second = tokenize_chunk(prepared, root / "tokens", omni, "train", 0, "job-2")
            self.assertEqual(first, second)

    def test_rejects_successful_output_with_wrong_record_count(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, omni = self.setup_inputs(root)
            with patch("finetuning.omnivoice_yoruba.tokenize_chunk.subprocess.run", self.fake_extractor(1)):
                with self.assertRaisesRegex(TokenizeError, "tokenized 1 records, expected 2"):
                    tokenize_chunk(prepared, root / "tokens", omni, "train", 0, "job-1")

    def test_rejects_tokenizer_output_that_drops_emotion_conditioning(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, omni = self.setup_inputs(root)
            with patch(
                "finetuning.omnivoice_yoruba.tokenize_chunk.subprocess.run",
                self.fake_extractor(2, preserve_conditioning=False),
            ):
                with self.assertRaisesRegex(TokenizeError, "conditioning metadata.*missing"):
                    tokenize_chunk(prepared, root / "tokens", omni, "train", 0, "job-1")

    def test_rejects_empty_instruction_before_starting_tokenizer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, omni = self.setup_inputs(root)
            chunk = prepared / "chunks/train/chunk-000000.jsonl"
            rows = [json.loads(line) for line in chunk.read_text(encoding="utf-8").splitlines()]
            rows[1]["instruct"] = "  "
            chunk.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            with patch("finetuning.omnivoice_yoruba.tokenize_chunk.subprocess.run") as run:
                with self.assertRaisesRegex(TokenizeError, "empty 'instruct'"):
                    tokenize_chunk(prepared, root / "tokens", omni, "train", 0, "job-1")
            run.assert_not_called()

    def test_rejects_non_finite_shard_duration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, omni = self.setup_inputs(root)
            with patch("finetuning.omnivoice_yoruba.tokenize_chunk.subprocess.run", self.fake_extractor(2)):
                result = tokenize_chunk(prepared, root / "tokens", omni, "train", 0, "job-1")
            data_list = result / "data.lst"
            fields = data_list.read_text().split()
            fields[-1] = "nan"
            data_list.write_text(" ".join(fields) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(TokenizeError, "invalid sample count/duration"):
                _validate_output(result, 2)

    def test_rejects_missing_chunk_and_invalid_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            prepared, omni = self.setup_inputs(root)
            with self.assertRaisesRegex(TokenizeError, "split must be train or val"):
                tokenize_chunk(prepared, root / "tokens", omni, "test", 0, "job-1")
            with self.assertRaisesRegex(TokenizeError, "chunk manifest not found"):
                tokenize_chunk(prepared, root / "tokens", omni, "train", 3, "job-1")


if __name__ == "__main__":
    unittest.main()
