from __future__ import annotations

from pathlib import Path
import importlib.util
import os
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT_ROOT)
os.environ["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")


def module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def run(command: list[str]) -> None:
    print("Running:", " ".join(command))
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


run([sys.executable, "-m", "pytest"])

OPTIONAL_CHECKS = [
    ("ruff", [sys.executable, "-m", "ruff", "check", "."]),
    ("black", [sys.executable, "-m", "black", "--check", "."]),
]

for module_name, command in OPTIONAL_CHECKS:
    if module_available(module_name):
        run(command)
    else:
        print(f"Skipping optional check: {module_name} is not installed")

print("All available checks passed.")
