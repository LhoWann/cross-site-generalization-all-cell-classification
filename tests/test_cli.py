"""Every command-line script starts, and the options that the documentation lists exist."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SCRIPTS = [
    "main",
    "run_multiseed",
    "evaluate_external",
    "aggregate_seeds",
    "significance_test",
    "complexity_benchmark",
]


def usage(script: str) -> subprocess.CompletedProcess:
    """Run a script with --help."""
    return subprocess.run(
        [sys.executable, str(SRC / f"{script}.py"), "--help"], capture_output=True, text=True, timeout=300, check=False
    )


@pytest.mark.parametrize("script", SCRIPTS)
def test_help_exits_cleanly(script: str) -> None:
    """--help imports the whole script, so this also catches missing dependencies."""
    result = usage(script)
    assert result.returncode == 0, result.stderr[-500:]
    assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize("script", ["run_multiseed", "evaluate_external"])
def test_options_in_the_reproducing_guide_exist(script: str) -> None:
    """Each option in the argument tables of docs/REPRODUCING.md is accepted by the script."""
    lines = (ROOT / "docs" / "REPRODUCING.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| `{script}.py` option"))
    cells = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells.append(line.split("|")[1])
    documented = set(re.findall(r"--[a-z][a-z-]*", " ".join(cells)))
    assert len(documented) >= 8
    help_text = usage(script).stdout
    assert [option for option in sorted(documented) if option not in help_text] == []