import csv
import json
import tempfile
import unittest
from pathlib import Path

from finetuning.omnivoice_yoruba.prepare_data import (
    DatasetError,
    _speaker_splits,
    prepare_manifests,
    read_index,
)


class PrepareOmniVoiceYorubaTests(unittest.TestCase):
    def make_dataset(self, root: Path) -> Path:
        (root / "audio" / "aa").mkdir(parents=True)
        rows = []
        for speaker_index in range(10):
            for item_index, emotion in enumerate(("PROFESSIONAL", "HAPPY", "EMPATHETIC")):
                relative = f"audio/aa/s{speaker_index}-{item_index}.wav"
                (root / relative).write_bytes(b"RIFF")
                rows.append({
                    "speakerId": f"speaker-{speaker_index}",
                    "transcript": " Ẹ kú àárọ̀ ",
                    "filename": relative,
                    "sentenceCode": f"sent-{item_index}",
                    "emotion": emotion,
                    "source_row": str(len(rows) + 2),
                })
        path = root / "line_index_Yoruba.tsv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_reads_wazobia_fields_and_resolves_audio_from_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            rows = read_index(index, root)
            self.assertEqual(len(rows), 30)
            self.assertEqual(rows[0].text, "Ẹ kú àárọ̀")
            self.assertEqual(rows[0].audio_path, (root / "audio/aa/s0-0.wav").resolve())

    def test_writes_speaker_disjoint_train_validation_and_test_manifests(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            output = root / "prepared"
            report = prepare_manifests(index, root, output, seed=13)

            self.assertEqual(report["records"], 30)
            speaker_sets = {}
            for split in ("train", "val", "test"):
                rows = [json.loads(line) for line in (output / f"{split}.jsonl").read_text().splitlines()]
                self.assertGreater(len(rows), 0)
                speaker_sets[split] = {row["speaker_id"] for row in rows}
                for row in rows:
                    self.assertEqual(row["language_id"], "yo")
                    self.assertNotIn("instruct", row)
                    self.assertTrue(Path(row["audio_path"]).is_absolute())
            self.assertFalse(speaker_sets["train"] & speaker_sets["val"])
            self.assertFalse(speaker_sets["train"] & speaker_sets["test"])
            self.assertFalse(speaker_sets["val"] & speaker_sets["test"])

    def test_emotion_conditioning_writes_mapped_instructions_and_split_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            output = root / "prepared-emotion"
            report = prepare_manifests(index, root, output, seed=13, conditioning_mode="emotion")

            instructions = {
                "PROFESSIONAL": "Speak in a neutral, professional tone.",
                "HAPPY": "Speak happily in a warm, upbeat tone.",
                "EMPATHETIC": "Speak with calm empathy, warmth, and attentive customer-service delivery.",
            }
            observed_labels = set()
            for split in ("train", "val", "test"):
                rows = [json.loads(line) for line in (output / f"{split}.jsonl").read_text().splitlines()]
                self.assertEqual({row["emotion"] for row in rows}, set(instructions))
                for row in rows:
                    self.assertEqual(row["instruct"], instructions[row["emotion"]])
                    observed_labels.add(row["emotion"])

            self.assertEqual(observed_labels, set(instructions))
            self.assertEqual(report["conditioning_mode"], "emotion")
            self.assertEqual(report["emotion_counts"], {label: 10 for label in instructions})
            self.assertEqual(report["emotion_speakers"], {label: 10 for label in instructions})
            self.assertEqual(report["split_emotion_counts"]["train"], {label: 8 for label in instructions})

    def test_emotion_conditioning_rejects_a_split_missing_one_label(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            with index.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            speaker_splits = _speaker_splits(read_index(index, root), seed=13)
            heldout_speaker = next(
                speaker for speaker, split in speaker_splits.items() if split == "test"
            )
            for row in rows:
                if row["speakerId"] == heldout_speaker and row["emotion"] == "HAPPY":
                    row["emotion"] = "PROFESSIONAL"
            with index.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)

            with self.assertRaisesRegex(DatasetError, "missing from test split: HAPPY"):
                prepare_manifests(index, root, root / "prepared", seed=13, conditioning_mode="emotion")

    def test_emotion_conditioning_rejects_blank_and_unknown_labels(self):
        for bad_label in ("", "APATHETIC"):
            with self.subTest(label=bad_label), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                index = self.make_dataset(root)
                with index.open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle, delimiter="\t"))
                rows[0]["emotion"] = bad_label
                with index.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(rows)

                with self.assertRaisesRegex(DatasetError, "emotion label"):
                    prepare_manifests(index, root, root / "prepared", conditioning_mode="emotion")

    def test_rejects_manifest_paths_that_escape_data_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            with index.open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            rows[0]["filename"] = "audio/../../outside.wav"
            with index.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaises(DatasetError):
                read_index(index, root)

    def test_reports_missing_audio_instead_of_silently_dropping_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            (root / "audio/aa/s0-0.wav").unlink()
            (root / "audio/aa/s0-1.wav").unlink()
            with self.assertRaisesRegex(DatasetError, "missing audio"):
                read_index(index, root)

    def test_reports_all_missing_audio_rows_in_one_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            (root / "audio/aa/s0-0.wav").unlink()
            (root / "audio/aa/s0-1.wav").unlink()
            with self.assertRaisesRegex(DatasetError, "2 missing audio files"):
                read_index(index, root)

    def test_rejects_duplicate_sample_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            with index.open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle, delimiter="\t"))
            rows[1]["filename"] = rows[0]["filename"]
            with index.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(DatasetError, "duplicate sample ID"):
                read_index(index, root)

    def test_reports_unindexed_audio_without_adding_it_to_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            (root / "audio/aa/unindexed.wav").write_bytes(b"RIFF")
            output = root / "prepared"
            report = prepare_manifests(index, root, output, seed=13)
            self.assertEqual(report["unindexed_wav_files"], 1)
            all_rows = [
                json.loads(line)
                for split in ("train", "val", "test")
                for line in (output / f"{split}.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(all_rows), 30)

    def test_refuses_to_reuse_output_with_stale_tokenization_chunks(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            output = root / "prepared"
            (output / "chunks/train").mkdir(parents=True)
            (output / "chunks/train/chunk-000000.jsonl").write_text("stale\n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetError, "output directory is not empty"):
                prepare_manifests(index, root, output, seed=13)

    def test_invalid_chunk_size_fails_before_writing_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            index = self.make_dataset(root)
            output = root / "prepared"
            with self.assertRaisesRegex(DatasetError, "chunk size"):
                prepare_manifests(index, root, output, chunk_size=0)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
