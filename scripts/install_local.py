"""Install the repository in editable mode without external packages.

This script writes a .pth file pointing to the repository root into the
current Python environment's site-packages directory. It avoids downloading
setuptools or other build tools, so it works in restricted environments.
"""
from __future__ import annotations

import argparse
import os
import sys
import sysconfig
from pathlib import Path


def install(repo_root: Path, *, pth_name: str = "gcm-local.pth") -> Path:
    site_packages = Path(sysconfig.get_paths()["purelib"])
    site_packages.mkdir(parents=True, exist_ok=True)
    target = site_packages / pth_name
    target.write_text(str(repo_root.resolve()) + os.linesep)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pth-name",
        default="gcm-local.pth",
        help="Name of the .pth file to create (default: gcm-local.pth)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    path_written = install(repo_root, pth_name=args.pth_name)
    print(f"Installed repository path to {path_written}")


if __name__ == "__main__":
    main()
