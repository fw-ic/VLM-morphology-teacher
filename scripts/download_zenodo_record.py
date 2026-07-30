#!/usr/bin/env python3
# Copyright (c) 2026 Futurewei Technologies, Inc.
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License. See LICENSE in the project root for
# license information.

"""Fetch Zenodo record metadata and write resumable download URL lists."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-id", required=True, help="Zenodo record id, e.g. 15106473")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--required-file",
        action="append",
        default=[],
        help="Only include these filenames in the download list. Repeatable. Defaults to all files.",
    )
    parser.add_argument(
        "--url-list",
        type=Path,
        default=None,
        help="Output URL list for aria2c/wget. Defaults to <output-dir>/aria2_urls.txt.",
    )
    return parser.parse_args()


def load_record(record_id: str) -> dict:
    url = f"https://zenodo.org/api/records/{record_id}"
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def file_url(file_info: dict) -> str:
    links = file_info.get("links", {})
    if "self" in links:
        return links["self"]
    if "download" in links:
        return links["download"]
    raise KeyError(f"No download link for {file_info.get('key')}")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record = load_record(str(args.record_id))

    record_path = args.output_dir / f"zenodo_record_{args.record_id}.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    files = record.get("files", [])
    required = set(args.required_file)
    if required:
        files = [file_info for file_info in files if file_info.get("key") in required]
        found = {file_info.get("key") for file_info in files}
        missing = sorted(required - found)
        if missing:
            raise FileNotFoundError(f"Files not listed in Zenodo record {args.record_id}: {missing}")

    url_list = args.url_list or (args.output_dir / "aria2_urls.txt")
    url_list.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for file_info in files:
        name = file_info["key"]
        lines.append(file_url(file_info))
        lines.append(f"  out={name}")
    url_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        "record_id": str(args.record_id),
        "record_path": str(record_path),
        "url_list": str(url_list),
        "files": [
            {
                "key": file_info.get("key"),
                "size": file_info.get("size"),
                "checksum": file_info.get("checksum"),
            }
            for file_info in files
        ],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
