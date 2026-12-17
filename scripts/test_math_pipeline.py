"""Offline checks. From the repo root run python scripts/test_math_pipeline.py."""
import csv
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cluster import check_eval_smoke as gate
from math_protocol import extract_boxed, is_correct, load_records

ev = importlib.import_module("13_evaluate_zeroshot")
sys.path.insert(0, str(ev.ROOT_DIR / "finetuning/tiny_aya_l2_thinker"))
from training_data import fingerprint, reviewed_traces, selection


class OfflineChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.start = ["evaluate", "--model", "local:Qwen3-4B", "--variant", "both",
                      "--condition", "yo_cot", "--run-tag", "fixture", "--limit", "1"]
        self.runtime = ["--local-artifact", "mock", "--local-thinking", "on",
                        "--thinking-token-budget", "3000", "--sleep", "0", "--retries", "0"]
        self.enterContext(patch.object(ev, "RESULTS_ROOT", self.root))
        self.enterContext(patch.object(gate, "RESULTS", self.root))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_boxes(self):
        self.assertEqual(extract_boxed(r"\boxed{4} \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        for last in (r"\boxed{}", r"\boxed{", r"\boxed with {unrelated}"):
            self.assertIsNone(extract_boxed(r"\boxed{1} " + last))
        self.assertTrue(is_correct("x=0.5", r"$\frac{1}{2}$"))
        for a, b in (("1,2", "12"), ("5%", "5"), (r"\text{yes}", r"\text{no}"),
                     ("100000000000000001", "100000000000000000"), ("x=1", "y=1")):
            self.assertFalse(is_correct(a, b))

    def test_local_raw_completion_mode(self):
        calls = []

        class FakeClient:
            def __init__(self, **kwargs):
                self.completions = SimpleNamespace(create=self.create)

            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[SimpleNamespace(text="\n\\boxed{4}", finish_reason="stop")],
                    usage=None, model="AfriqueGemma-4B")

        fake_openai = SimpleNamespace(OpenAI=FakeClient)
        with patch.dict(sys.modules, {"openai": fake_openai}):
            result = ev.call_model({
                "backend": "local", "model": "AfriqueGemma-4B", "api_mode": "completion",
                "base_url": "http://127.0.0.1:1234/v1",
            }, "Yoruba question\nShort instruction", 512, 0.1)
        self.assertEqual(result["content"], "\n\\boxed{4}")
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(calls, [{
            "model": "AfriqueGemma-4B", "prompt": "Yoruba question\nShort instruction",
            "max_tokens": 512, "temperature": 0.1,
        }])

    def test_dataset_pairing(self):
        with patch.object(ev, "DATA_VARIANT", "yor_num_words_v1"):
            words = ev.load_questions("yo_cot")
        with patch.object(ev, "DATA_VARIANT", "yor_num_mixed_v1"):
            mixed = ev.load_questions("yo_cot")
        self.assertEqual([r["id"] for r in words], [r["id"] for r in mixed])
        self.assertEqual([sum(a["question_tgt"] != b["question_tgt"]
                              for a, b in zip(words, mixed) if a["split"] == level)
                          for level in ev.SPLITS], [117, 36, 21, 9])

    def test_paired_run_resume_and_offline_rescore(self):
        empty = dict(content="", reasoning="", finish_reason="length")
        box = dict(content=r"\boxed{70}", reasoning="", finish_reason="stop")
        outputs = [empty, box, RuntimeError("offline"), box] + [box] * 4
        with patch.object(sys, "argv", self.start + self.runtime):
            with patch.object(ev, "call_model", side_effect=outputs) as calls:
                with self.assertRaisesRegex(SystemExit, "request errors"):
                    ev.main()
                self.assertEqual(calls.call_count, 8)
            folder = self.root / "paired_reports/fixture/yo_cot"
            with (folder / "Paired_summary.csv").open(encoding="utf-8-sig") as f:
                first = next(csv.DictReader(f))
            self.assertEqual(first["paired_questions"], "3")
            with patch.object(ev, "call_model", return_value=box) as calls:
                ev.main()
                self.assertEqual(calls.call_count, 1)
        gate_args = ["check", "fixture", "1", "--max-tokens", "5000", "yo_cot"]
        with patch.object(sys, "argv", gate_args):
            gate.main()
        with patch.object(sys, "argv", gate_args + ["--strict-output"]):
            with self.assertRaises(SystemExit):
                gate.main()
        raw = list(self.root.rglob("*.jsonl"))
        self.assertEqual(len(raw), 2)
        for path in raw:
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                row.pop("scorer_version")
                row.pop("sample_limit")
                row["correct"] = False
                row["extracted"] = "stale"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        before = {p: p.read_bytes() for p in raw}
        with patch.object(sys, "argv", self.start + ["--score-only"]), patch.object(ev, "call_model") as calls:
            ev.main()
            calls.assert_not_called()
        self.assertEqual(before, {p: p.read_bytes() for p in raw})
        with (folder / "rescore-boxed-v2/Paired_summary.csv").open(encoding="utf-8-sig") as f:
            summary = list(csv.DictReader(f))
        self.assertEqual(summary[0]["paired_questions"], "4")
        self.assertEqual(summary[0]["both_correct"], "1")
        self.assertEqual(summary[5]["attempted_pairs"], "1")
        self.assertEqual(summary[10]["attempted_pairs"], "3")
        with raw[0].open("ab") as f:
            f.write(before[raw[0]])
        with self.assertRaises(ValueError):
            load_records(raw[0])

    def test_trace_review(self):
        args = SimpleNamespace(thinking_language="yoruba", reasoning_jsonl=self.root / "review.jsonl",
                               max_train_samples=0, max_eval_samples=0, seed=42, train_fraction=0.5)
        splits = {split: {key: dict(id=key, prompt=key, question_en=key, target=r"\boxed{1}")
                          for key in keys}
                  for split, keys in (("train", "abcd"), ("validation", "e"), ("test", "f"))}
        chosen = selection(args, splits)
        rows = [dict(r, review_status="approved", reasoning_yoruba="fixture", steps_yoruba=["fixture"],
                     example_sha256=fingerprint(r)) for group in chosen.values() for r in group]
        def read(items):
            args.reasoning_jsonl.write_text("".join(json.dumps(r) + "\n" for r in items))
            return reviewed_traces(args, splits, chosen)
        self.assertEqual(len(read(rows)), 3)
        for changes in (dict(id="f"), dict(review_status="pending"), dict(prompt="other"),
                        dict(steps_yoruba=[]), dict(reasoning_yoruba="<|END_THINKING|>")):
            with self.assertRaises(SystemExit):
                read([dict(rows[0], **changes), *rows[1:]])


if __name__ == "__main__":
    unittest.main()
