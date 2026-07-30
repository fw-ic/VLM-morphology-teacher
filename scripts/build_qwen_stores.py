#!/usr/bin/env python3
# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

"""Build public reproduction stores from cached Qwen option-scoring parquet files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.morphology_vqa_teacher.store import STORE_DIR, SURVEYS, build_store, store_path  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surveys", default=",".join(SURVEYS), help="comma-separated surveys to build")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    surveys = [survey.strip() for survey in args.surveys.split(",") if survey.strip()]
    for survey in surveys:
        existing = store_path(survey)
        out = STORE_DIR / f"{survey}.npz"
        if existing.exists() and not args.overwrite:
            print(f"skip existing {existing}")
            continue
        report = build_store(survey)
        print(f"wrote {out} n_galaxies={report.get('n_galaxies')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
