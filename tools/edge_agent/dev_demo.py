"""Create and execute a real-model controller smoke task, not an engine benchmark."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repo = root / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "def aggregate(n):\n"
        "    result = 0\n"
        "    for _ in range(8):\n"
        "        for value in range(n):\n"
        "            result += value\n"
        "    return result\n",
        encoding="utf-8",
    )
    for command in [
        ["init"],
        ["add", "."],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.com",
            "commit",
            "-m",
            "Initial smoke fixture",
        ],
    ]:
        subprocess.run(["git", *command], cwd=repo, check=True, capture_output=True)
    (root / "verify.py").write_text(
        "import runpy\n"
        "f=runpy.run_path('app.py')['aggregate']\n"
        "for n in [-7,-1,0,1,2,100,10000]:\n"
        "    assert type(f(n)) is int, f'Wrong output type for n={n}'\n"
        "    assert f(n)==8*sum(range(n)), f'Wrong answer for n={n}'\n",
        encoding="utf-8",
    )
    (root / "bench.py").write_text(
        "import json,runpy,time\n"
        "f=runpy.run_path('app.py')['aggregate']\n"
        "start=time.perf_counter()\n"
        "for _ in range(10): f(25000)\n"
        "print(json.dumps({'latency_ms':(time.perf_counter()-start)*100}))\n",
        encoding="utf-8",
    )
    config = {
        "editable_globs": ["app.py"],
        "build": [
            sys.executable,
            "-c",
            "compile(open('app.py').read(),'app.py','exec')",
        ],
        "correctness": [sys.executable, str(root / "verify.py")],
        "benchmark": [sys.executable, str(root / "bench.py")],
        "metric": "latency_ms",
        "direction": "min",
        "repetitions": 3,
        "min_improvement": 0.05,
        "timeout_seconds": 30,
        "min_candidates_before_finish": 2,
    }
    (root / "evaluator.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (root / "task.md").write_text(
        "Reduce the latency of aggregate(n) in app.py. Preserve exactly its integer "
        "outputs for all integer inputs, including non-positive n. Inspect the "
        "source, make an implementation change, and evaluate it before finishing. "
        "Only app.py is editable.",
        encoding="utf-8",
    )
    (root / "model-options.json").write_text(
        json.dumps({"chat_template_kwargs": {"enable_thinking": False}}),
        encoding="utf-8",
    )
    controller = Path(__file__).with_name("agent.py")
    return subprocess.run(
        [
            sys.executable,
            str(controller),
            "--repo-path",
            str(repo),
            "--task-file",
            str(root / "task.md"),
            "--output-dir",
            str(root / "output"),
            "--eval-config",
            str(root / "evaluator.json"),
            "--endpoint",
            args.endpoint,
            "--model",
            args.model,
            "--model-options",
            str(root / "model-options.json"),
            "--max-output-tokens",
            "1024",
            "--max-steps",
            "12",
        ]
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
