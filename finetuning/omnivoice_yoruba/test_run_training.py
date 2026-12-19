import json
import tempfile
import unittest
from pathlib import Path

from finetuning.omnivoice_yoruba.run_training import (
    TrainingConfigError,
    prepare_runtime_config,
    snapshot_run_inputs,
)


class RunTrainingTests(unittest.TestCase):
    def test_emotion_training_config_uses_instructions_and_preserves_baseline(self):
        config_dir = Path(__file__).parent / "config"
        baseline = json.loads((config_dir / "train_config_finetune_sdpa.json").read_text())
        emotion = json.loads((config_dir / "train_config_finetune_emotion_sdpa.json").read_text())

        self.assertEqual(baseline["instruct_ratio"], 0.0)
        self.assertEqual(baseline["only_instruct_ratio"], 0.0)
        self.assertEqual(emotion["instruct_ratio"], 1.0)
        self.assertEqual(emotion["only_instruct_ratio"], 0.5)
        for key, value in baseline.items():
            if key not in {"instruct_ratio", "only_instruct_ratio"}:
                self.assertEqual(emotion[key], value, key)

    def write_complete_checkpoint(self, path: Path) -> None:
        path.mkdir(parents=True)
        for name in ("model.safetensors", "optimizer.bin", "scheduler.bin", "random_states_0.pkl"):
            (path / name).write_bytes(b"state")

    def test_selects_newest_complete_checkpoint_and_writes_runtime_resume_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_complete_checkpoint(root / "checkpoint-500")
            self.write_complete_checkpoint(root / "checkpoint-1000")
            (root / "checkpoint-250").mkdir()
            template = root / "template.json"
            template.write_text(json.dumps({"steps": 5000, "save_steps": 250, "resume_from_checkpoint": None}), encoding="utf-8")
            config_path = prepare_runtime_config(template, root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["resume_from_checkpoint"], str((root / "checkpoint-1000").resolve()))

    def test_archives_newer_incomplete_checkpoint_and_resumes_from_previous_complete(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_complete_checkpoint(root / "checkpoint-500")
            (root / "checkpoint-1000").mkdir()
            template = root / "template.json"
            template.write_text(json.dumps({"steps": 5000, "save_steps": 250}), encoding="utf-8")
            config_path = prepare_runtime_config(template, root)
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.assertEqual(config["resume_from_checkpoint"], str((root / "checkpoint-500").resolve()))
            self.assertTrue((root / "incomplete-checkpoints/checkpoint-1000").is_dir())

    def test_refuses_to_overwrite_existing_incomplete_checkpoint_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_complete_checkpoint(root / "checkpoint-500")
            (root / "checkpoint-1000").mkdir()
            archive = root / "incomplete-checkpoints/checkpoint-1000"
            archive.parent.mkdir()
            archive.mkdir()
            template = root / "template.json"
            template.write_text(json.dumps({"steps": 5000, "save_steps": 250}), encoding="utf-8")
            with self.assertRaisesRegex(TrainingConfigError, "archive already exists"):
                prepare_runtime_config(template, root)

    def test_starts_new_run_when_output_directory_has_no_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            template = root / "template.json"
            template.write_text(json.dumps({"steps": 5000, "save_steps": 250, "resume_from_checkpoint": "old"}), encoding="utf-8")
            config = json.loads(prepare_runtime_config(template, root / "run").read_text(encoding="utf-8"))
            self.assertIsNone(config["resume_from_checkpoint"])

    def test_refuses_run_with_only_incomplete_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "checkpoint-500").mkdir()
            template = root / "template.json"
            template.write_text(json.dumps({"steps": 5000, "save_steps": 250}), encoding="utf-8")
            with self.assertRaisesRegex(TrainingConfigError, "no complete checkpoint"):
                prepare_runtime_config(template, root)

    def test_refuses_to_resume_from_checkpoint_after_configured_training_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.write_complete_checkpoint(root / "checkpoint-5000")
            template = root / "template.json"
            template.write_text(json.dumps({"steps": 5000, "save_steps": 250}), encoding="utf-8")
            with self.assertRaisesRegex(TrainingConfigError, "already reached configured steps"):
                prepare_runtime_config(template, root)

    def test_rejects_invalid_save_interval_before_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            template = root / "template.json"
            template.write_text(json.dumps({"steps": 5000, "save_steps": 0}), encoding="utf-8")
            with self.assertRaisesRegex(TrainingConfigError, "save_steps must be a positive integer"):
                prepare_runtime_config(template, root / "run")

    def test_snapshots_configs_and_refuses_changed_inputs_on_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train_config = root / "train.json"
            data_config = root / "data.json"
            run_dir = root / "run"
            train_config.write_text('{"steps":100,"save_steps":10}\n', encoding="utf-8")
            data_config.write_text('{"train":[],"dev":[]}\n', encoding="utf-8")
            snapshot_run_inputs(train_config, data_config, run_dir)
            self.assertEqual((run_dir / "source_train_config.json").read_bytes(), train_config.read_bytes())
            self.assertEqual((run_dir / "source_data_config.json").read_bytes(), data_config.read_bytes())
            data_config.write_text('{"train":["changed"]}\n', encoding="utf-8")
            with self.assertRaisesRegex(TrainingConfigError, "data config changed for existing run"):
                snapshot_run_inputs(train_config, data_config, run_dir)


if __name__ == "__main__":
    unittest.main()
