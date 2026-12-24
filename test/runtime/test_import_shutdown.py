"""Importing the public package must also allow a clean interpreter exit."""
import subprocess
import sys


def test_package_import_exits_cleanly():
    result = subprocess.run(
        [sys.executable, "-c", "import infinilm; print('imported', flush=True)"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "imported" in result.stdout
