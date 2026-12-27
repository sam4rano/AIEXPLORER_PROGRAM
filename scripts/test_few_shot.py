"""Offline tests for the optional few-shot evaluator and paired comparison."""
import importlib
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from few_shot_protocol import load_examples, render_prompt, validate_separation
from cluster.compare_few_shot import compare

ev = importlib.import_module("13_evaluate_zeroshot")
EXAMPLES = ev.ROOT_DIR / "scripts/cluster/few_shot_examples_v1.json"


class FewShotTests(unittest.TestCase):
    def test_render_and_separation(self):
        examples, digest = load_examples(EXAMPLES)
        self.assertEqual(len(digest), 64)
        yo = render_prompt("Final problem", examples, "yoruba")
        en = render_prompt("Final problem", examples, "english")
        self.assertIn(r"\boxed{5}", yo)
        self.assertIn("Subtract three", en)
        self.assertNotEqual(yo, en)
        with self.assertRaises(ValueError):
            validate_separation(examples, [{"question_tgt": examples[0]["question_yoruba"]}])

    def test_resume_and_changed_prompt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev, "RESULTS_ROOT", Path(tmp)):
            args = ["evaluate", "--model", "local:Qwen3-8B", "--local-artifact", "mock",
                    "--variant", "words", "--condition", "yo_cot", "--run-tag", "fixture",
                    "--limit", "1", "--sleep", "0", "--retries", "0",
                    "--few-shot-file", str(EXAMPLES), "--few-shot-language"]
            output = {"content": r"\boxed{5}", "reasoning": "test", "finish_reason": "stop"}
            with patch.object(sys, "argv", args + ["yoruba"]), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                with patch.object(ev, "call_model", return_value=output) as call:
                    ev.main()
                    self.assertEqual(call.call_count, 4)
                with patch.object(ev, "call_model") as call:
                    ev.main()
                    call.assert_not_called()
            with patch.object(sys, "argv", args + ["english"]), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit):
                    ev.main()
            rows = [json.loads(s) for s in next(Path(tmp).rglob("*.jsonl")).read_text().splitlines()]
            self.assertTrue(all("+fewshot-yoruba-" in r["prompt_version"] for r in rows))

    def test_paired_comparison(self):
        base = {str(i): {"split": level, "correct": False, "extracted": None,
                         "truncated": False, "model": "test", "prompt_version": "zero"}
                for i, level in enumerate(("low", "medium", "high", "top"))}
        yo = {k: dict(v, prompt_version="yo", correct=True, extracted="5") for k, v in base.items()}
        en = {k: dict(v, prompt_version="en") for k, v in base.items()}
        rows = compare([base, yo, en], 1)
        self.assertEqual(rows[0]["change_pp"], 100)
        self.assertEqual(rows[5]["change_pp"], 0)
        with self.assertRaises(ValueError):
            compare([base, {}, en], 1)


if __name__ == "__main__":
    unittest.main()
