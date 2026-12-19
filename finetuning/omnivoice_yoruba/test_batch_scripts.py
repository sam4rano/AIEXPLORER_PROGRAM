import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).parent


class BatchScriptTests(unittest.TestCase):
    def test_batch_wrappers_parse_and_use_pre_timeout_checkpoints(self):
        for name in ("prepare_data.sbatch", "tokenize_chunk.sbatch", "train.sbatch"):
            path = ROOT / name
            self.assertTrue(path.is_file(), f"missing batch wrapper: {name}")
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            content = path.read_text(encoding="utf-8")
            self.assertIn("#SBATCH --time=23:30:00", content)
            self.assertIn("set -euo pipefail", content)
            self.assertIn("echo", content)
            self.assertIn("Python executable not found", content)
            self.assertIn('"$PYTHON" --version', content)

    def test_tokenizer_wrapper_requires_array_task_and_has_single_gpu_limit(self):
        content = (ROOT / "tokenize_chunk.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:nvidia:1", content)
        self.assertIn("SLURM_ARRAY_TASK_ID", content)
        self.assertIn("--chunk-id", content)

    def test_prepare_wrapper_exposes_conditioning_mode_to_manifest_builder(self):
        content = (ROOT / "prepare_data.sbatch").read_text(encoding="utf-8")
        self.assertIn("CONDITIONING_MODE=${4:-baseline}", content)
        self.assertIn('--conditioning-mode "$CONDITIONING_MODE"', content)
        self.assertIn('|| "$CONDITIONING_MODE" == emotion', content)

    def test_training_wrapper_checks_shared_storage_before_writing_run(self):
        content = (ROOT / "train.sbatch").read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:nvidia:1", content)
        self.assertIn("findmnt", content)
        self.assertIn("run_training.py", content)


if __name__ == "__main__":
    unittest.main()
