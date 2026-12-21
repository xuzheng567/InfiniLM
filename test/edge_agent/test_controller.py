"""Behavioral tests for validation gates and best-state recovery."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.edge_agent.agent import Evaluator, Journal, ModelClient, Workspace, run_loop


class FakeClient:
    tokens = 0

    def __init__(self, actions):
        self.actions = iter(actions)

    def next(self, messages):
        return json.dumps(next(self.actions))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "repo"
        self.root.mkdir()
        (self.root / "app.py").write_text("correct = True\nlatency = 100\n")
        (self.root / ".gitignore").write_text("__pycache__/\n")
        for args in [
            ["init"],
            ["add", "."],
            [
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-m",
                "fixture",
            ],
        ]:
            process = subprocess.run(
                ["git", *args], cwd=self.root, capture_output=True, text=True
            )
            if process.returncode:
                raise RuntimeError(process.stderr)
        self.workspace = Workspace(self.root, ["app.py", "new.py"])
        self.journal = Journal(Path(self.temp.name) / "evidence")
        self.config = {
            "build": [sys.executable, "-B", "-c", "import app"],
            "correctness": [
                sys.executable,
                "-B",
                "-c",
                "import app; assert app.correct",
            ],
            "benchmark": [
                sys.executable,
                "-B",
                "-c",
                "import app,json; print(json.dumps({'ms':app.latency}))",
            ],
            "metric": "ms",
            "direction": "min",
            "repetitions": 2,
            "min_improvement": 0.05,
        }

    def run_actions(self, actions, **kwargs):
        return run_loop(
            self.workspace,
            Evaluator(self.workspace, self.config, self.journal),
            FakeClient(actions),
            "Improve latency without changing correctness.",
            self.journal,
            **kwargs,
        )

    def test_accept_then_reject_preserves_best(self):
        result = self.run_actions(
            [
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = 60\n",
                },
                {"action": "evaluate", "hypothesis": "First improvement."},
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = 90\n",
                },
                {"action": "evaluate", "hypothesis": "A worse candidate."},
                {"action": "finish", "summary": "Finished."},
            ]
        )
        self.assertEqual(result["best"]["median"], 60)
        self.assertEqual(result["accepted_count"], 1)
        self.assertIn("latency = 60", (self.root / "app.py").read_text())

    def test_wrong_answer_cannot_win_by_speed(self):
        result = self.run_actions(
            [
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = False\nlatency = 1\n",
                },
                {"action": "evaluate", "hypothesis": "Fast but incorrect."},
                {"action": "finish", "summary": "Finished."},
            ]
        )
        self.assertEqual(result["accepted_count"], 0)
        self.assertIn("latency = 100", (self.root / "app.py").read_text())
        events = (self.journal.output / "events.jsonl").read_text()
        self.assertIn("correctness failed", events)

    def test_early_finish_rejected_until_search_gate(self):
        self.config["min_candidates_before_finish"] = 2
        result = self.run_actions(
            [
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = 99\n",
                },
                {"action": "evaluate", "hypothesis": "Insufficient gain."},
                {"action": "finish", "summary": "Too early."},
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = 50\n",
                },
                {"action": "evaluate", "hypothesis": "A materially better candidate."},
                {"action": "finish", "summary": "Validated."},
            ]
        )
        self.assertEqual(result["accepted_count"], 1)
        self.assertEqual(result["best"]["median"], 50)
        self.assertIn(
            "try a different hypothesis",
            (self.journal.output / "agent.log").read_text(),
        )

    def test_budget_discards_unvalidated_new_file(self):
        self.run_actions(
            [
                {
                    "action": "write",
                    "path": "new.py",
                    "content": "unvalidated = True\n",
                },
            ],
            max_steps=1,
        )
        self.assertFalse((self.root / "new.py").exists())

    def test_line_endings_only_skip_expensive_candidate_evaluation(self):
        original = (self.root / "app.py").read_bytes()
        result = self.run_actions(
            [
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\r\nlatency = 100\r\n",
                },
                {"action": "evaluate", "hypothesis": "An unchanged rewrite."},
                {"action": "finish", "summary": "No improvement."},
            ],
            max_steps=3,
        )
        self.assertEqual(result["accepted_count"], 0)
        self.assertEqual((self.root / "app.py").read_bytes(), original)
        self.assertFalse(list(self.journal.output.glob("002*")))
        self.assertIn(
            "Make substantive source edits",
            (self.journal.output / "events.jsonl").read_text(),
        )

    def test_return_to_baseline_skips_candidate_evaluation(self):
        original = (self.root / "app.py").read_bytes()
        self.run_actions(
            [
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = 50\n",
                },
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = 100\n",
                },
                {"action": "evaluate", "hypothesis": "Reverted before testing."},
            ],
            max_steps=3,
        )
        self.assertEqual((self.root / "app.py").read_bytes(), original)
        self.assertFalse(list(self.journal.output.glob("002*")))

    def test_inspection_budget_requires_edit_and_allows_recovery(self):
        self.config["max_inspection_steps"] = 1
        result = self.run_actions(
            [
                {"action": "read", "path": "app.py"},
                {"action": "read", "path": "app.py"},
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = 50\n",
                },
                {"action": "evaluate", "hypothesis": "Measured improvement."},
                {"action": "finish", "summary": "Finished."},
            ]
        )
        self.assertEqual(result["accepted_count"], 1)
        events = [
            json.loads(s)
            for s in (self.journal.output / "events.jsonl").read_text().splitlines()
        ]
        blocked = next(
            e for e in events if e["kind"] == "tool_result" and e["step"] == 1
        )
        self.assertIn("Inspection limit reached", blocked["result"]["error"])

    def test_nonfinite_metric_rejected(self):
        result = self.run_actions(
            [
                {
                    "action": "write",
                    "path": "app.py",
                    "content": "correct = True\nlatency = float('nan')\n",
                },
                {"action": "evaluate", "hypothesis": "Invalid measurement."},
                {"action": "finish", "summary": "Finished."},
            ]
        )
        self.assertEqual(result["accepted_count"], 0)

    def test_invalid_source_restored(self):
        result = self.run_actions(
            [
                {"action": "write", "path": "app.py", "content": "invalid python (\n"},
                {"action": "evaluate", "hypothesis": "Compilation fails."},
                {"action": "finish", "summary": "Finished."},
            ]
        )
        self.assertEqual(result["best"]["median"], 100)
        self.assertIn("correct = True", (self.root / "app.py").read_text())

    def test_protected_and_escape_paths(self):
        for path in ["../outside", ".git/config", "test.py"]:
            with self.assertRaises(ValueError):
                self.workspace.write(path, "bad")

    def test_dirty_worktree_refused(self):
        (self.root / "app.py").write_text("changed")
        with self.assertRaises(ValueError):
            Workspace(self.root, ["app.py"])

    def test_command_timeout_is_failure(self):
        evaluator = Evaluator(self.workspace, {"timeout_seconds": 0.2}, self.journal)
        with self.assertRaisesRegex(RuntimeError, "124"):
            evaluator.command(
                "timeout", [sys.executable, "-c", "import time; time.sleep(30)"]
            )

    def test_model_transport_and_secret_redaction(self):
        requests_seen = []
        contents = [
            '{"action":"finish"}',
            'provider thinking prefix</think>\n{"action":"finish"}',
            '{"action":"write","content":"keep </think> literal"}',
        ]

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests_seen.append(
                    (
                        self.path,
                        self.headers.get("Authorization"),
                        json.loads(
                            self.rfile.read(int(self.headers["Content-Length"]))
                        ),
                    )
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": contents[len(requests_seen) - 1]
                                    }
                                }
                            ],
                            "usage": {"total_tokens": 5},
                        }
                    ).encode()
                )

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                old_key = os.environ.get("EDGE_AGENT_API_KEY")
                os.environ["EDGE_AGENT_API_KEY"] = "test-secret"
                try:
                    client = ModelClient(
                        f"http://127.0.0.1:{server.server_port}/v1",
                        "test-model",
                        self.journal,
                        options={"chat_template_kwargs": {"enable_thinking": False}},
                    )
                    responses = [
                        client.next([{"role": "user", "content": "Optimize."}])
                        for _ in contents
                    ]
                finally:
                    if old_key is None:
                        os.environ.pop("EDGE_AGENT_API_KEY", None)
                    else:
                        os.environ["EDGE_AGENT_API_KEY"] = old_key
                self.assertEqual(json.loads(responses[0])["action"], "finish")
                self.assertEqual(json.loads(responses[1])["action"], "finish")
                self.assertEqual(
                    json.loads(responses[2])["content"], "keep </think> literal"
                )
                self.assertEqual(client.tokens, 15)
                self.assertEqual(requests_seen[0][0], "/v1/chat/completions")
                self.assertEqual(requests_seen[0][1], "Bearer test-secret")
                self.assertFalse(
                    requests_seen[0][2]["chat_template_kwargs"]["enable_thinking"]
                )
                self.assertNotIn(
                    "test-secret", (self.journal.output / "agent.log").read_text()
                )
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
