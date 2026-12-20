#!/usr/bin/env python3
"""Execute a built notebook end-to-end and fail on any kernel exception.

The synthetic lab is offline; the scheduled workflow runs this so the committed
notebook cannot rot. Pass ``--kernel ticker-ml`` when the kernelspec is
registered (``nix develop`` / ``tools/install_kernel.py``).

    python tools/validate_notebook.py
    python tools/validate_notebook.py notebooks/synthetic_lab.ipynb --kernel ticker-ml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbclient
import nbformat

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "notebooks" / "synthetic_lab.ipynb"


def validate(path: str | Path, *, timeout: int = 900, kernel: str = "python3") -> int:
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    notebook = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(
        notebook,
        timeout=timeout,
        kernel_name=kernel,
        resources={"metadata": {"path": str(Path(path).parent)}},
    )
    try:
        client.execute()
    except (
        nbclient.exceptions.CellExecutionError,
        nbclient.exceptions.CellTimeoutError,
        nbclient.exceptions.DeadKernelError,
    ) as exc:
        failed = next(
            (
                cell
                for cell in client.nb.cells
                if cell.cell_type == "code" and cell.get("execution_count") is None
            ),
            None,
        )
        label = ""
        if failed is not None and failed.source.splitlines():
            label = f" in {failed.source.splitlines()[0]!r}"
        print(f"[error]{label}: {exc}", file=sys.stderr)
        return 1
    count = sum(1 for cell in client.nb.cells if cell.cell_type == "code")
    print(f"{Path(path).name}: executed {count} code cell(s) with no errors")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default=str(DEFAULT))
    parser.add_argument("--timeout", type=int, default=900, help="seconds per cell")
    parser.add_argument("--kernel", default="python3")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not Path(args.path).is_file():
        print(f"notebook not found: {args.path}", file=sys.stderr)
        return 2
    return validate(args.path, timeout=args.timeout, kernel=args.kernel)


if __name__ == "__main__":
    raise SystemExit(main())
