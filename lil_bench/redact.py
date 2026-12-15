"""Prepare a copy of a saved benchmark for public sharing."""

from __future__ import annotations

import argparse
import gzip
import ipaddress
import json
import os
import re
import sys
import tempfile
import zlib
from pathlib import Path

from . import SCHEMA, collectives, server

# Match UUIDs, including both MIG formats, without changing model names like GPU-FP8.
DEVICE = re.compile(
    r"(?:MIG-GPU|GPU|MIG)-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?:/\d+/\d+)?", re.I
)
PRIVATE_OPTIONS = ("--container", "--server-log", "--api-key-file")
LEVELS = ("minimal", "standard", "strict")
CREDENTIAL = re.compile(r"(?i)(\bBearer\s+)[^\s,;]+|(https?://)[^/\s@]+(?=@)|\blilb_[\w-]{16,}")
ADDRESS = re.compile(
    r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)"
    r"|(?<![\w:])\[?(?:f[cd][\da-f]{2}|fe[89ab][\da-f]):[\da-f:]+\]?", re.I
)
PRIVATE_NETWORKS = tuple(ipaddress.ip_network(cidr) for cidr in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "169.254.0.0/16",
    "fc00::/7", "fe80::/10",
))


def mask_address(match: re.Match) -> str:
    try:
        address = ipaddress.ip_address(match.group().strip("[]"))
    except ValueError:
        return match.group()
    return "redacted.invalid" if any(address in network for network in PRIVATE_NETWORKS) else match.group()


def add_level(parser: argparse.ArgumentParser, *, offline: bool = False) -> None:
    flags = ("--redact", "--level") if offline else ("--redact",)
    parser.add_argument(*flags, choices=LEVELS, default="standard",
                        help="redaction for the shared copy (default: standard). "
                             "Minimal keeps host details. Strict also clears diagnostic logs.")


def key_file_option(name: str) -> bool:
    name = name.replace("_", "-")
    return name.startswith("api-key-") and "api-key-file".startswith(name)


def mask_options(argv: list[str], *, client: bool, minimal: bool) -> None:
    if not isinstance(argv, list):
        raise ValueError
    if not client:
        argv[:] = server.redact_argv(argv)
    skip = False
    for index, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        option, separator, _ = arg.partition("=")
        # The client stores the original spelling of argparse's unique prefixes.
        if client:
            if len(option) <= 2:
                continue
            secret = any(name.startswith(option) for name in ("--token", "--api-key"))
            private = any(name.startswith(option) for name in PRIVATE_OPTIONS)
        else:
            secret = False
            private = option.startswith("--") and key_file_option(option[2:])
        if secret or (private and not minimal):
            replacement = "***" if secret else "[redacted]"
            if separator:
                argv[index] = option + "=" + replacement
            elif index + 1 < len(argv):
                argv[index + 1] = replacement
                skip = True


def mask_identifiers(results: dict, serving: dict) -> set[str]:
    """Return runner directories that can also occur in log messages."""
    diagnostics = (results.get("bench") or {}).get("startup_diagnostics") or {}
    # uname -a also embeds the node name, even if the hostname command failed.
    for key in ("hostname", "uname"):
        if diagnostics.get(key):
            diagnostics[key] = "[redacted]"

    options = serving.get("options") or {}
    for key in options:
        if key_file_option(key):
            options[key] = "[redacted]"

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
    return directories


def redact(document: dict, level: str = "standard") -> None:
    """Apply the selected policy to a freshly parsed copy, never to the local run."""
    if level not in LEVELS:
        raise ValueError
    minimal = level == "minimal"
    results = document.get("results") or {}
    serving = document.get("server") or {}
    mask_options((document.get("client") or {}).get("argv") or [], client=True, minimal=minimal)
    mask_options(serving.get("argv") or [], client=False, minimal=minimal)
    if serving.get("options"):
        serving["options"] = server.redact_options(serving["options"])
    directories = [] if minimal else sorted(mask_identifiers(results, serving), key=len, reverse=True)
    if level == "strict":
        # Preserve structured phase, telemetry, topology and tuning data used by the site.
        bench = results.get("bench") or {}
        log = (document.get("flare") or {}).get("log") or {}
        if "bench_log_tail" in results:
            results["bench_log_tail"] = ""
        if "event_log" in bench:
            bench["event_log"] = []
        if "text" in log:
            log["text"] = ""

    # Device lists also appear in nested environments, logs and nvidia-smi text.
    aliases = {}

    def mask_device(match):
        device = match.group().lower()
        return aliases.setdefault(device, f"[device-{len(aliases)}]")

    def visit(value, field=""):
        if isinstance(value, str):
            value = CREDENTIAL.sub(r"\1\2***", value)
            if not minimal:
                value = ADDRESS.sub(mask_address, value)
                if field in ("bench_log_tail", "event_log", "text", "argv", "bench_command"):
                    for directory in directories:
                        value = value.replace(directory, "[redacted]/")
            return DEVICE.sub(mask_device, value)
        if isinstance(value, dict):
            for key, item in value.items():
                if field in ("environment", "env") and server.SECRET.search(key) and isinstance(item, str):
                    value[key] = "***"
                else:
                    value[key] = visit(item, key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = visit(item, field)
        return value

    visit(document)


def load_result(source: Path, level: str) -> dict:
    """Fail closed on unreadable or unsupported reports, even for manual uploads."""
    try:
        payload = source.read_bytes()
        document = json.loads(gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload)
        if not isinstance(document, dict) or document.get("schema") not in (SCHEMA, collectives.SCHEMA):
            raise ValueError
        redact(document, level)
        return document
    except (ValueError, TypeError, AttributeError, EOFError, gzip.BadGzipFile, zlib.error) as error:
        raise ValueError("Expected a lil-bench or collectives result in JSON or gzip format.") from error


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="lil-bench redact", description=__doc__)
    parser.add_argument("source", type=Path, help="saved lil-bench result (.json or .json.gz)")
    parser.add_argument("output", type=Path, help="new review file (plain JSON, never overwritten)")
    add_level(parser, offline=True)
    args = parser.parse_args(argv)
    try:
        document = load_result(args.source, args.redact)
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
    except ValueError:
        print("Expected a valid lil-bench or collectives result in JSON or gzip format.", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"Cannot read or write the result: {error.strerror}", file=sys.stderr)
        return 1
    print("No upload made. Review the copy for private URLs, paths, notes and log content before upload.")
    return 0
