"""Offline export of a saved standard benchmark for review before publication."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
import tempfile
import zlib
from pathlib import Path

from . import SCHEMA

# Match UUIDs, including both MIG formats, without changing model names like GPU-FP8.
DEVICE = re.compile(
    r"(?:MIG-GPU|GPU|MIG)-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?:/\d+/\d+)?", re.I
)
PRIVATE_OPTIONS = ("--container", "--server-log", "--api-key-file")


def mask_options(argv: list[str], *, client: bool) -> None:
    for index, arg in enumerate(argv):
        option, separator, _ = arg.partition("=")
        # The client stores the original spelling of argparse's unique prefixes.
        if client:
            private = len(option) > 2 and any(name.startswith(option) for name in PRIVATE_OPTIONS)
        else:
            private = option.replace("_", "-") == "--api-key-file"
        if private:
            if separator:
                argv[index] = option + "=[redacted]"
            elif index + 1 < len(argv):
                argv[index + 1] = "[redacted]"


def redact(document: dict) -> None:
    """Mask known identifiers in a freshly parsed result, leaving its measurements in place."""
    results = document.get("results") or {}
    diagnostics = (results.get("bench") or {}).get("startup_diagnostics") or {}
    # uname -a also embeds the node name, even if the hostname command failed.
    for key in ("hostname", "uname"):
        if diagnostics.get(key):
            diagnostics[key] = "[redacted]"

    mask_options((document.get("client") or {}).get("argv") or [], client=True)
    server = document.get("server") or {}
    mask_options(server.get("argv") or [], client=False)
    options = server.get("options") or {}
    if "api-key-file" in options:
        options["api-key-file"] = "[redacted]"

    # Replace the deepest directory first so a shared parent cannot hide
    # the start of a longer path before we mask it in the log.
    command = results.get("bench_command") or []
    directories = set()
    for index, arg in enumerate(command):
        if (index < 2 or command[index - 1] == "--output") and Path(arg).is_absolute():
            path = Path(arg)
            if path.parent != Path(path.anchor):
                command[index] = "[redacted]/" + path.name
                directories.add(str(path.parent) + "/")
    if results.get("bench_log_tail"):
        for directory in sorted(directories, key=len, reverse=True):
            results["bench_log_tail"] = results["bench_log_tail"].replace(directory, "[redacted]/")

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
        # Publish only a complete copy. A same-directory hard link cannot
        # overwrite another file, including the input or a concurrent export.
        temporary = tempfile.NamedTemporaryFile(dir=args.output.parent, mode="w", encoding="utf-8", delete=False)
        try:
            with temporary:
                json.dump(document, temporary, indent=2, allow_nan=False)
                temporary.write("\n")
            os.link(temporary.name, args.output)
        finally:
            os.unlink(temporary.name)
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
