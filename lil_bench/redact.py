"""Offline export of a saved standard benchmark for review before publication."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import zlib
from pathlib import Path

from . import SCHEMA

# Match UUIDs, including both MIG formats, without changing model names like GPU-FP8.
DEVICE = re.compile(
    r"(?:MIG-GPU|GPU|MIG)-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?:/\d+/\d+)?", re.I
)
PRIVATE_OPTIONS = ("--container", "--server-log", "--api-key-file")


def redact(document: dict) -> None:
    """Mask known identifiers in a freshly parsed result, leaving its measurements in place."""
    results = document.get("results") or {}
    diagnostics = (results.get("bench") or {}).get("startup_diagnostics") or {}
    # uname -a also embeds the node name, even if the hostname command failed.
    for key in ("hostname", "uname"):
        if diagnostics.get(key):
            diagnostics[key] = "[redacted]"

    argv = (document.get("client") or {}).get("argv") or []
    for index, arg in enumerate(argv):
        option, separator, _ = arg.partition("=")
        if option in PRIVATE_OPTIONS:
            if separator:
                argv[index] = option + "=[redacted]"
            elif index + 1 < len(argv):
                argv[index + 1] = "[redacted]"

    # The runner records its interpreter, script and output paths, and echoes
    # the output path in its log. Leave model arguments and other options alone.
    command = results.get("bench_command") or []
    for index, arg in enumerate(command):
        if (index < 2 or command[index - 1] == "--output") and Path(arg).is_absolute():
            directory = str(Path(arg).parent)
            if directory != "/":
                command[index] = "[redacted]/" + Path(arg).name
                if results.get("bench_log_tail"):
                    results["bench_log_tail"] = results["bench_log_tail"].replace(directory + "/", "[redacted]/")

    # Device lists also appear in nested environments, logs and nvidia-smi text.
    aliases = {}

    def mask_device(match):
        device = match.group().lower()
        return aliases.setdefault(device, f"[device-{len(aliases)}]")

    def visit(value):
        if isinstance(value, str):
            return DEVICE.sub(mask_device, value)
        if isinstance(value, dict):
            for key, item in value.items():
                value[key] = visit(item)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = visit(item)
        return value

    visit(document)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="lil-bench redact", description=__doc__)
    parser.add_argument("source", type=Path, help="saved lil-bench result (.json or .json.gz)")
    parser.add_argument("output", type=Path, help="new review file (plain JSON, never overwritten)")
    args = parser.parse_args(argv)
    try:
        payload = args.source.read_bytes()
        document = json.loads(gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload)
        if not isinstance(document, dict) or document.get("schema") != SCHEMA:
            raise ValueError
        redact(document)
        text = json.dumps(document, indent=2, allow_nan=False) + "\n"
        # The copy can still contain private notes and server logs.
        with open(args.output, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
            stream.write(text)
    except FileExistsError:
        print("Output already exists. Choose a new file.", file=sys.stderr)
        return 1
    except (ValueError, TypeError, AttributeError, EOFError, gzip.BadGzipFile, zlib.error):
        print(f"Expected a valid {SCHEMA} result in JSON or gzip format.", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Cannot read or write the result: {error.strerror}", file=sys.stderr)
        return 1
    print("No upload made. Review the copy for private URLs, paths, notes and log content before upload.")
    return 0
