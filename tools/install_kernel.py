#!/usr/bin/env python3
"""Install a Jupyter kernelspec pinned to this project's interpreter.

Editors discover kernels through ``jupyter kernelspec list``. A bare ``python3``
spec resolves ``python`` through ``PATH``, so a notebook can silently run under
a different interpreter (and import a different ``ticker_ml``) than the one
under test. This writes a spec whose ``argv`` names the interpreter by absolute
path and pins ``PYTHONPATH`` to ``src/``.

Precedence: ``--python``, the active virtualenv, ``.direnv/python`` (the Nix dev
shell), ``.venv``, then the running interpreter.

    python tools/install_kernel.py
    python tools/install_kernel.py --python .direnv/python \
        --display-name "ticker-ml (nix dev shell)"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

KERNEL_NAME = "ticker-ml"
DISPLAY_NAME = "ticker-ml"

ROOT = Path(__file__).resolve().parent.parent
DIRENV_PYTHON = ROOT / ".direnv" / "python"
VENV_PYTHON = ROOT / ".venv" / "bin" / "python"


def target_python(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().absolute()
    if sys.prefix != sys.base_prefix:
        return Path(sys.executable)
    if DIRENV_PYTHON.exists():
        return DIRENV_PYTHON
    if VENV_PYTHON.exists():
        return VENV_PYTHON
    return Path(sys.executable)


def user_data_dir() -> Path:
    override = os.environ.get("JUPYTER_DATA_DIR")
    if override:
        return Path(override) / "kernels"
    local = ROOT / ".jupyter-data"
    if local.is_dir():
        return local / "kernels"
    return Path.home() / ".local" / "share" / "jupyter" / "kernels"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Install the ticker-ml kernelspec.")
    parser.add_argument("--python", default=None)
    parser.add_argument("--display-name", default=DISPLAY_NAME)
    args = parser.parse_args(argv)

    python = target_python(args.python)
    if not python.exists():
        print(f"interpreter not found: {python}", file=sys.stderr)
        return 1

    target = user_data_dir() / KERNEL_NAME
    spec = {
        "argv": [str(python), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": args.display_name,
        "language": "python",
        "env": {"PYTHONPATH": str(ROOT / "src")},
        "metadata": {"debugger": True},
    }
    text = json.dumps(spec, indent=1) + "\n"
    spec_path = target / "kernel.json"
    if spec_path.is_file() and spec_path.read_text() == text:
        return 0

    target.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
