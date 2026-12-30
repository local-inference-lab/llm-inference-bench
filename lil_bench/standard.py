"""``lil-bench``: the standardized benchmark of a running Karmic Kraken container or Flare server.

Run it in the serving container itself::

    docker exec --privileged -it -e LIL_BENCH_TOKEN=lilb_... <container> lil-bench

It checks the uploader identity, reads the exact serving command from
``/proc``, records hardware and PCIe topology, runs p2pmark, the standard
prefill/decode matrix (``llm_decode_bench.py``) while sampling GPU clocks and
throttle reasons, then saves and uploads one result document.

A Flare image holds only the ``flare`` binary, so for Flare lil-bench runs
beside the container (``lil-bench --url http://127.0.0.1:8000``) and reads
the container, its startup log and the package through Docker
(``lil_bench.flare``); only the server's GPUs are recorded.

A server started with an API key (Flare ``--api-key-file``, vLLM
``--api-key``) needs that key: ``--api-key-file PATH`` or ``LIL_BENCH_API_KEY``.
It goes to the server only and is never uploaded.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import DEFAULT_SITE, SCHEMA, STANDARD, TOKEN_URL_PATH, VERSION
from . import collectives, flare, integrity, inventory, p2p, server, telemetry, upload

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "llm_decode_bench.py"
TOKEN_FORMAT = re.compile(r"^lilb_[A-Za-z0-9_-]{20,64}$")
RESULT_DIRS = ("/cache/lil-bench", os.path.expanduser("~/.cache/lil-bench"), "/tmp/lil-bench")
EXIT_NO_TOKEN = 2
EXIT_SERVER = 3
EXIT_BENCH = 4
EXIT_UPLOAD = 5
API_KEY_FILE_LIMIT = 64 * 1024
# Copies of the API key are masked in the output and the result; a shorter key
# would also hit unrelated text, so only its exact places (the serving command)
# are masked.
MASK_MIN_LENGTH = 8

# The standard matrix. Changing any value is a new STANDARD version.
PROFILES = {
    "standard": {
        "prefill_contexts": [32768, 131072],
        "concurrency": [1, 8, 16],
        "contexts": [0, 65536, 131072],
        "duration": 30.0,
        "prefill_duration": 20.0,
        "max_tokens": 2048,
        "idle_check_s": 5,
    },
    # Minutes instead of half an hour; uploaded runs are flagged and kept out of statistics.
    "quick": {
        "prefill_contexts": [8192],
        "concurrency": [1, 2],
        "contexts": [0, 8192],
        "duration": 5.0,
        "prefill_duration": 4.0,
        "max_tokens": 256,
        "idle_check_s": 1,
    },
}


class Output:
    """Plain, line-oriented progress that survives ``docker exec`` without a TTY."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout
        self.color = self.stream.isatty() and os.environ.get("NO_COLOR") is None
        self.lock = threading.Lock()
        self.secrets: list[str] = []  # printed as *** wherever they appear

    def _paint(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def line(self, text: str = "", code: str = "") -> None:
        for secret in self.secrets:
            text = text.replace(secret, "***")
        with self.lock:
            print(self._paint(text, code) if code else text, file=self.stream, flush=True)

    def step(self, text: str) -> None:
        self.line(f"▶ {text}", "1;36")

    def info(self, text: str) -> None:
        self.line(f"  {text}")

    def ok(self, text: str) -> None:
        self.line(f"  ✓ {text}", "32")

    def warn(self, text: str) -> None:
        self.line(f"  ! {text}", "33")

    def error_panel(self, title: str, lines: list[str]) -> None:
        width = max(len(title), *(len(line) for line in lines)) + 4
        bar = "━" * width
        self.line(bar, "1;31")
        self.line(f"  {title}", "1;31")
        self.line(bar, "1;31")
        for line in lines:
            self.line(f"  {line}", "31" if not line.startswith("  ") else "1")
        self.line(bar, "1;31")


def fmt_ctx(tokens: int) -> str:
    return "0" if tokens == 0 else f"{tokens // 1024}k" if tokens >= 1024 else str(tokens)


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 60}:{seconds % 60:02d}" if seconds < 3600 else f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------

def fit_context(requested: int, output_tokens: int, max_model_len: int | None) -> tuple[int | None, str | None]:
    """The context that fits the model limit, trimmed by at most 10 %."""
    if not max_model_len:
        return requested, None
    room = max_model_len - output_tokens - 64
    if requested <= room:
        return requested, None
    if requested > 0 and room >= requested * 0.9:
        return room, f"trimmed to {room:,} tokens by max_model_len {max_model_len:,}"
    return None, f"context {fmt_ctx(requested)} + {output_tokens} output tokens exceeds max_model_len {max_model_len:,}"


def concurrency_skip(concurrency: int, max_num_seqs: int, source: str | None = None) -> str:
    """Why a cell above --max-num-seqs (Flare: the concurrency) is not measured: expected, not a failure."""
    setting = {
        "vllm_default": f"vLLM's default --max-num-seqs {max_num_seqs}",
        "flare_argv": f"Flare --max-concurrency {max_num_seqs}",
        "flare_package": f"the Flare package's concurrency {max_num_seqs}",
    }.get(source or "", f"--max-num-seqs {max_num_seqs}")
    return (f"the server runs at most {max_num_seqs} requests at once ({setting}), so C{concurrency} would measure "
            f"a queue, not {concurrency} concurrent users; expected with this configuration")


def server_kv_tokens(state: dict, dcp: int | None) -> int:
    """KV capacity of the whole server in tokens (see server.kv_capacity).

    vLLM's kv_cache_size_tokens and Flare's flare_total_kv_tokens already
    count the whole server; blocks × block size is one rank's share and is
    multiplied by the DCP size.
    """
    tokens = state.get("kv_tokens") or 0
    if state.get("kv_tokens_source") in ("vllm", "flare"):
        return tokens
    return tokens * (dcp or 1)


def build_plan(profile: dict, limits: dict) -> list[dict]:
    """Every standard cell with its effective context or the reason it is skipped.

    ``limits``: max_model_len, max_num_seqs, kv_tokens (KV budget in tokens,
    DCP included). KV skips mirror llm_decode_bench's own capacity rule.
    """
    cells = []
    max_model_len = limits.get("max_model_len")
    for ctx in profile["prefill_contexts"]:
        effective, note = fit_context(ctx, 1, max_model_len)
        cells.append({"kind": "prefill", "requested_context": ctx, "context": effective,
                      "status": "planned" if effective else "skipped", "reason": note})
    kv = limits.get("kv_tokens") or 0
    max_num_seqs = limits.get("max_num_seqs") or 0
    for ctx in profile["contexts"]:
        effective, note = fit_context(ctx, profile["max_tokens"], max_model_len)
        for conc in profile["concurrency"]:
            cell = {"kind": "decode", "concurrency": conc, "requested_context": ctx, "context": effective,
                    "status": "planned", "reason": note}
            if effective is None:
                cell["status"] = "skipped"
            elif max_num_seqs and conc > max_num_seqs:
                cell.update(status="skipped", reason=concurrency_skip(conc, max_num_seqs, limits.get("max_num_seqs_source")))
            elif kv and not (effective == 0 and max_num_seqs and conc <= max_num_seqs) and \
                    conc * (effective + profile["max_tokens"]) > kv:
                need = conc * (effective + profile["max_tokens"])
                cell.update(status="skipped", reason=f"needs {need:,} KV tokens, the server has {kv:,}")
            cells.append(cell)
    return cells


def estimate_seconds(plan: list[dict], profile: dict) -> float:
    total = 90.0  # inventory, p2pmark, calibration
    decode_contexts = set()
    for cell in plan:
        if cell["status"] != "planned":
            continue
        if cell["kind"] == "prefill":
            total += profile["prefill_duration"] + 10 + cell["context"] / 10000
        else:
            decode_contexts.add(cell["context"])
            total += profile["duration"] + 12 + cell["context"] / 20000
    total += 15 * len(decode_contexts)  # one prefix-cache scout per context
    return total


def skipped_lines(plan: list[dict]) -> list[str]:
    """Skipped cells, one line per reason (C16 at every context is one line)."""
    groups: dict[tuple, list[str]] = {}
    for cell in plan:
        if cell["status"] != "skipped":
            continue
        name = "prefill" if cell["kind"] == "prefill" else f"decode C{cell['concurrency']}"
        groups.setdefault((name, cell["reason"]), []).append(fmt_ctx(cell["requested_context"]))
    return [f"{name} @ ctx {', '.join(contexts)}: {reason}" for (name, reason), contexts in groups.items()]


# ---------------------------------------------------------------------------
# Events and phases
# ---------------------------------------------------------------------------

EVENT_PATTERNS = [
    ("prefill_start", re.compile(r"^prefill start ctx=(\S+)")),
    ("prefill_done", re.compile(r"^prefill (?:done|skipped) ctx=(\S+)")),
    ("cell_start", re.compile(r"^cell start C=(\d+) ctx=(\S+)")),
    ("cell_ready", re.compile(r"^(?:ready|measure start) C=(\d+) ctx=(\S+)")),
    ("cell_end", re.compile(r"^cell end C=(\d+) ctx=(\S+)")),
    ("cell_skipped", re.compile(r"^cell skipped C=(\d+) ctx=(\S+)")),
    ("decode_warmup", re.compile(r"^decode warmup (start|done)")),
]


def classify(event: str):
    for kind, pattern in EVENT_PATTERNS:
        match = pattern.match(event)
        if match:
            return kind, match.groups()
    return None, ()


def read_events(path: Path) -> list[dict]:
    events = []
    try:
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return events


def phases_from_events(events: list[dict]) -> list[dict]:
    """Prefill and decode phases with wall-clock windows (measured part separately)."""
    phases: list[dict] = []
    open_phase: dict | None = None
    decode_warmup = False
    for item in events:
        kind, groups = classify(item["event"])
        t = item["t"]
        if kind == "decode_warmup":
            decode_warmup = groups[0] == "start"
            continue
        if kind == "prefill_start":
            open_phase = {"kind": "prefill", "context": groups[0], "start": t, "measure_start": t}
        elif kind == "prefill_done" and open_phase and open_phase["kind"] == "prefill":
            open_phase["end"] = t
            phases.append(open_phase)
            open_phase = None
        elif kind == "cell_start" and not decode_warmup:
            open_phase = {"kind": "decode", "concurrency": int(groups[0]), "context": groups[1], "start": t}
        elif kind == "cell_ready" and open_phase and open_phase["kind"] == "decode":
            open_phase["measure_start"] = t
        elif kind == "cell_end" and open_phase and open_phase["kind"] == "decode" and not decode_warmup:
            open_phase["end"] = t
            open_phase.setdefault("measure_start", open_phase["start"])
            phases.append(open_phase)
            open_phase = None
    return phases


class EventFollower(threading.Thread):
    """Prints a progress line for every benchmark phase as it starts and ends."""

    def __init__(self, path: Path, out: Output, total_steps: int, first_step: int, deadline_estimate: float):
        super().__init__(name="lil-bench-events", daemon=True)
        self.path, self.out = path, out
        self.step = first_step
        self.total = total_steps
        self.estimate = deadline_estimate
        self.started = time.time()
        self.stop_event = threading.Event()
        self.offset = 0
        self.warmup = False

    def run(self) -> None:
        while not self.stop_event.is_set():
            self.poll()
            self.stop_event.wait(0.5)
        self.poll()

    def stop(self) -> None:
        self.stop_event.set()
        self.join(timeout=5)

    def eta(self) -> str:
        elapsed = time.time() - self.started
        left = max(0.0, self.estimate - elapsed)
        finish = datetime.now().astimezone().timestamp() + left
        return f"elapsed {fmt_duration(elapsed)}, ~{fmt_duration(left)} left (≈{datetime.fromtimestamp(finish).strftime('%H:%M')})"

    def poll(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as handle:
                handle.seek(self.offset)
                chunk = handle.read()
                self.offset = handle.tell()
        except OSError:
            return
        for line in chunk.splitlines():
            try:
                event = json.loads(line)["event"]
            except (ValueError, KeyError):
                continue
            self.show(event)

    def show(self, event: str) -> None:
        kind, groups = classify(event)
        if kind == "decode_warmup":
            self.warmup = groups[0] == "start"
            if self.warmup:
                self.out.info("decode warmup …")
            return
        if self.warmup and kind in ("cell_start", "cell_end", "cell_ready"):
            return
        if kind == "prefill_start":
            self.step += 1
            self.out.step(f"[{self.step}/{self.total}] prefill {groups[0]} — {self.eta()}")
        elif kind == "cell_start":
            self.step += 1
            self.out.step(f"[{self.step}/{self.total}] decode C{groups[0]} @ ctx {groups[1]} — {self.eta()}")
        elif kind == "cell_skipped":
            self.out.warn(f"decode C{groups[0]} @ ctx {groups[1]} skipped by the benchmark (KV capacity)")
        elif event.startswith("prefill done"):
            self.out.ok(event.replace("prefill done ", "prefill "))
        elif kind == "cell_end":
            match = re.search(r"tps=([-\d.]+)", event)
            if match and float(match.group(1)) >= 0:
                self.out.ok(f"C{groups[0]} @ {groups[1]}: {float(match.group(1)):,.1f} tok/s")
            else:
                self.out.warn(f"C{groups[0]} @ {groups[1]}: no valid measurement (see the result for the reason)")
        elif event.startswith(("calibration", "startup WARNING")):
            self.out.info(event)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def load_bench_module():
    spec = importlib.util.spec_from_file_location("llm_decode_bench", BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def free_gpu_memory(indices: list[int] | None = None) -> list[int]:
    try:
        import pynvml
        pynvml.nvmlInit()
        free = []
        for i in range(pynvml.nvmlDeviceGetCount()) if indices is None else indices:
            memory = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i))
            free.append(memory.free // 2**20)
        return free
    except Exception:  # noqa: BLE001
        return []


def run_p2pmark(out: Output, hardware: dict, base_url: str | None, directory: Path | None,
                selection: dict | None = None, api_key: str | None = None) -> dict:
    """p2pmark next to the loaded model; ``lil_bench.p2p`` keeps it out of the server's way.

    ``selection`` (UUIDs and NVML indices) limits it to the server's GPUs.
    """
    try:
        bench = load_bench_module()
        from rich.console import Console
        # None when /metrics has no request gauges: p2pmark then treats the server as busy.
        busy = (lambda: server.busy_requests(base_url, timeout=0.5, strict=True, api_key=api_key)) if base_url else None
        indices = selection["indices"] if selection else None
        env = {"CUDA_VISIBLE_DEVICES": ",".join(selection["uuids"])} if selection else None
        return p2p.measure(out, hardware, bench, free_fn=lambda: free_gpu_memory(indices), busy_fn=busy,
                           directory=directory, console=Console(force_terminal=out.color, width=120), env=env)
    except Exception as error:  # noqa: BLE001 - p2pmark never fails the benchmark
        out.warn(f"p2pmark error: {type(error).__name__}: {error}")
        return {"status": "error", "error": f"{type(error).__name__}: {error}", "ran": False}


def bench_command(base_url: str, model_id: str, profile: dict, plan: list[dict], output: Path, dcp: int | None) -> list[str]:
    prefill = [c["context"] for c in plan if c["kind"] == "prefill" and c["status"] == "planned"]
    decode = [c for c in plan if c["kind"] == "decode" and c["status"] == "planned"]
    contexts = sorted({c["context"] for c in decode})
    concurrency = sorted({c["concurrency"] for c in decode})
    cmd = [
        sys.executable, str(BENCH),
        "--host", base_url, "--model", model_id,
        "--concurrency", ",".join(map(str, concurrency or [1])),
        "--contexts", ",".join(map(str, contexts or [0])),
        "--duration", str(profile["duration"]),
        "--max-tokens", str(profile["max_tokens"]),
        "--display-mode", "plain",
        "--output", str(output),
        "--no-resume",
        "--no-calibration-cache",
        "--hw-monitor-interval", "2",
    ]
    if prefill:
        cmd += ["--standalone-prefill", "--prefill-contexts", ",".join(map(str, prefill)),
                "--prefill-duration", str(profile["prefill_duration"])]
    else:
        cmd += ["--skip-prefill"]
    if dcp and dcp > 1:
        cmd += ["--dcp-size", str(dcp)]
    return cmd


def result_dir() -> Path:
    for candidate in RESULT_DIRS:
        path = Path(candidate)
        # /cache is the images' cache volume; beside a Flare container on a host
        # without it, the results go to the home directory instead.
        if candidate.startswith("/cache/") and not path.parent.is_dir():
            continue
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write-test"
            probe.write_text("")
            probe.unlink()
            return path
        except OSError:
            continue
    raise OSError("no writable directory for results")


def save(document: dict, directory: Path) -> Path:
    path = directory / f"{document['run_id']}.json.gz"
    path.write_bytes(upload.compress(document))
    return path


def summarize(document: dict) -> dict:
    """Headline numbers, stored with the result and printed at the end."""
    bench = document.get("results", {}).get("bench") or {}
    prefill = {}
    for ctx, row in (bench.get("prefill") or {}).items():
        if isinstance(row, dict):
            prefill[ctx] = {k: row.get(k) for k in ("tok_per_sec", "ttft_seconds", "prompt_tokens", "samples")}
    decode = []
    for row in bench.get("results") or []:
        decode.append({
            "concurrency": row.get("concurrency"), "context": row.get("context_tokens"),
            "tok_s": row.get("aggregate_tps"), "per_user_tok_s": row.get("per_request_avg_tps"),
            "ttft_p50": row.get("ttft_p50"), "capacity_limited": row.get("capacity_limited"),
            "failure": row.get("failure_reason") or None,
            "spec_accept_length": row.get("server_spec_accept_length") or None,
        })
    verdicts = [p["analysis"]["verdict"] for p in document.get("phases", []) if "analysis" in p]
    order = ["no_data", "ok", "power_capped", "thermal", "hw_slowdown"]
    code = document.get("integrity") or {}
    return {
        "engine": document.get("engine", "vllm"),
        "integrity": {"status": code.get("status"), "changed": code.get("changed_count", 0),
                      "added": code.get("added_count", 0), "removed": code.get("removed_count", 0)},
        "prefill": prefill,
        "decode": decode,
        "throttle_verdict": max(verdicts, key=order.index) if verdicts else "no_data",
        "p2pmark_status": (document.get("results", {}).get("p2pmark") or {}).get("status"),
        "p2pmark_reused": bool((document.get("results", {}).get("p2pmark") or {}).get("reused")),
    }


def print_summary(out: Output, document: dict) -> None:
    summary = document["summary"]
    out.line()
    out.line("Results", "1")
    for ctx, row in summary["prefill"].items():
        tps = row.get("tok_per_sec")
        label = fmt_ctx(int(ctx)) if str(ctx).isdigit() else ctx
        value = f"{tps:,.0f} tok/s, TTFT {row.get('ttft_seconds')} s" if isinstance(tps, (int, float)) else "—"
        out.info(f"prefill {label:>5}: {value}")
    rows = {}
    for row in summary["decode"]:
        rows.setdefault(row["context"], {})[row["concurrency"]] = row
    concs = sorted({r["concurrency"] for r in summary["decode"]})
    if concs:
        out.info("decode tok/s  " + "".join(f"{'C' + str(c):>10}" for c in concs))
        for ctx in sorted(rows):
            cells = []
            for c in concs:
                row = rows[ctx].get(c)
                value = row and row.get("tok_s")
                cells.append(f"{value:>10,.1f}" if isinstance(value, (int, float)) and value >= 0 else f"{'—':>10}")
            out.info(f"ctx {fmt_ctx(ctx):>8}  " + "".join(cells))
    for line in skipped_lines(document["plan"]):
        out.info(f"not measured: {line}")
    verdict = summary["throttle_verdict"]
    (out.ok if verdict in ("ok", "no_data") else out.warn)(f"GPU clocks during the run: {verdict}")
    for phase in document["phases"]:
        analysis = phase.get("analysis") or {}
        if analysis.get("verdict") not in (None, "ok", "no_data"):
            out.warn(f"  {phase['name']}: {analysis['verdict']}")
    for item in document["hardware"].get("tuning", []) + document["analysis"].get("overclock", []):
        out.warn(f"GPU {item['gpu']}: {item['detail']}")
    links = document["analysis"].get("pcie") or []
    for item in links:
        if item["issues"]:
            out.warn(f"GPU {item['gpu']} PCIe: {'; '.join(item['issues'])}")
    if links and not any(item["issues"] for item in links) and all(item["error_counters"] for item in links):
        changes = sum(item["link_speed_changes"] for item in links)
        out.ok("PCIe links: no replays, errors or retraining under load"
               + (f" ({changes} speed change(s) between idle and load are link power management)" if changes else ""))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def no_token(out: Output, site: str, reason: str) -> int:
    out.error_panel("No LIL benchmark identifier", [
        reason,
        "Results are uploaded under your GitHub account; the container needs your identifier.",
        f"1. Open {site}{TOKEN_URL_PATH} and sign in with GitHub.",
        "2. Run the command shown there, for example:",
        "     docker exec --privileged -it -e LIL_BENCH_TOKEN=lilb_… <container> lil-bench",
        "To measure without uploading: lil-bench --no-upload",
    ])
    return EXIT_NO_TOKEN


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="lil-bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="run", choices=("run", "upload", "inventory", "whoami"),
                        help="'lil-bench collectives --help' measures the GPUs' all-reduce transports instead")
    parser.add_argument("file", nargs="?", help="result file for 'upload'")
    parser.add_argument("--token", default=os.environ.get("LIL_BENCH_TOKEN", ""),
                        help="uploader identifier (default: $LIL_BENCH_TOKEN)")
    parser.add_argument("--site", default=os.environ.get("LIL_BENCH_SITE", DEFAULT_SITE))
    parser.add_argument("--url", default="", help="server URL (default: the port of the vLLM process in this container, "
                                                   "else of the only Flare container or process on this machine)")
    parser.add_argument("--container", default="", help="the Flare container to describe (default: the one serving --url)")
    parser.add_argument("--server-log", default="", help="Flare startup log, for a Flare server started outside Docker")
    parser.add_argument("--profile", choices=sorted(PROFILES), default="standard",
                        help="'quick' is for testing the setup; its uploads are kept out of statistics")
    parser.add_argument("--no-upload", action="store_true", help="measure and save locally only")
    parser.add_argument("--no-p2pmark", action="store_true")
    parser.add_argument("--allow-busy", action="store_true",
                        help="measure even if the server has other requests (flagged; p2pmark does not run next to them)")
    parser.add_argument("--note", default="", help="free text stored with the result (max 500 characters)")
    parser.add_argument("--api-key-file", default="",
                        help="file with the server's API key (Flare --api-key-file, vLLM --api-key); default: "
                             "$LIL_BENCH_API_KEY. The key goes to the server only and is never uploaded")
    # Defined so that "--api-key VALUE" is refused instead of being read as --api-key-file.
    parser.add_argument("--api-key", dest="api_key_argv", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.api_key_argv is not None:
        parser.error("the API key is not taken on the command line, where every process list shows it: "
                     "use --api-key-file PATH or set LIL_BENCH_API_KEY")
    return args


def read_api_key(args) -> tuple[str, str | None]:
    """The server's API key and where it came from: ``--api-key-file``, else ``$LIL_BENCH_API_KEY``.

    Surrounding whitespace is not part of the key (Flare trims its key file
    the same way). ValueError says what is wrong without quoting the key.
    """
    if args.api_key_file:
        path = Path(args.api_key_file)
        source = f"--api-key-file {path}"
        try:
            if path.stat().st_size > API_KEY_FILE_LIMIT:
                raise ValueError(f"{path} is larger than {API_KEY_FILE_LIMIT // 1024} KiB: not an API key file")
            key = path.read_bytes().decode("utf-8").strip()
        except UnicodeDecodeError:
            raise ValueError(f"{path} is not UTF-8 text") from None
        except OSError as error:
            raise ValueError(f"cannot read {path}: {error.strerror or error}") from None
        if not key:
            raise ValueError(f"{path} is empty")
    else:
        key, source = os.environ.get("LIL_BENCH_API_KEY", "").strip(), "LIL_BENCH_API_KEY"
        if not key:
            return "", None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in key):
        raise ValueError(f"the key from {source} spans several lines or contains control characters")
    return key, source


def flare_target(args, docker, api_key: str | None = None) -> dict | None:
    """The Flare server to measure ({"url", "container"}), or None for a vLLM server.

    --container or --server-log name one and a --url that answers as Flare is
    one. Without them a vLLM process in lil-bench's own container comes
    first, then the only Flare container (or ``flare run`` process) on this
    machine; several of them need --url or --container. On a host, /proc also
    shows the processes of other containers: a vLLM process there wins only
    when there is no Flare server.
    """
    url = args.url.rstrip("/")
    if args.container:
        if docker is None:
            raise flare.DockerError("--container needs the Docker socket or the docker CLI")
        return {"url": url or flare.container_url(docker.inspect(args.container)), "container": args.container}
    if url:
        return {"url": url, "container": None} if args.server_log or server.is_flare(url, api_key=api_key) else None
    process = server.find_server()
    if process and server.own_namespace(process["pid"]):
        return None
    if docker is not None:
        container, why = flare.find_container(docker, None)
        if container:
            return {"url": flare.container_url(container), "container": container.get("Name", "").lstrip("/")}
        if why and why.startswith("several"):
            raise flare.DockerError(why.replace("pass --container", "pass --url or --container"))
    candidates = flare.find_processes(None)
    if len(candidates) > 1:
        raise flare.DockerError(f"{len(candidates)} flare run processes on this machine; pass --url")
    if candidates:
        port = flare.flare_port(flare.run_options(candidates[0]["argv"])["options"])
        return {"url": f"http://127.0.0.1:{port}", "container": None}
    return None


def unanswered(out: Output, base_url: str, error: Exception, key_source: str | None) -> int:
    """The error panel for a server whose /v1/models fails; a refused key says what to pass."""
    status = getattr(error, "code", None)
    if status in (401, 403) and key_source:
        out.error_panel("The server rejected the API key", [
            f"{base_url}/v1/models: HTTP {status}",
            f"The key from {key_source} is not the one the server was started with."])
    elif status in (401, 403):
        out.error_panel("The server needs an API key", [
            f"{base_url}/v1/models: HTTP {status}",
            "Give lil-bench the key the server was started with (Flare --api-key-file, vLLM --api-key):",
            "  lil-bench --api-key-file PATH, or LIL_BENCH_API_KEY in the environment"])
    else:
        out.error_panel("The server does not answer", [f"{base_url}/v1/models: {error}",
                                                         "Wait until the model has loaded and try again."])
    return EXIT_SERVER


def _flare_worker_error(out: Output, args, docker, target: dict) -> int | None:
    if args.url:
        return None
    container = None
    if target["container"] and docker:
        try:
            container = docker.inspect(target["container"])
        except flare.DockerError:
            container = None
    if container:
        argv = [container.get("Path") or "", *(container.get("Args") or [])]
    else:
        process = flare.find_process(target["url"] or None)
        argv = (process or {}).get("argv") or []
    options = flare.run_options(argv)["options"] if argv else {}
    rank = flare.flare_rank(options)
    if rank == 0:
        return None
    log: dict = {}
    if args.server_log:
        try:
            log = flare.parse_log(Path(args.server_log).read_text(errors="replace"))
        except OSError:
            log = {}
    nodes = flare.flare_nodes(options, log)
    nnodes = nodes["nnodes"] if nodes else None
    out.error_panel("This machine runs a worker rank without an API", [
        f"The server spans {nnodes} machines; this one is node rank {rank}." if nnodes
        else f"This machine runs Flare worker rank {rank}.",
        "Run lil-bench on node rank 0, which serves the API.",
    ])
    return EXIT_SERVER


def prepare_flare(out: Output, args, docker, target: dict, api_key: str | None = None,
                  key_source: str | None = None):
    """The API state and description of a Flare server, or an exit code after an error panel."""
    if code := _flare_worker_error(out, args, docker, target):
        return code
    base_url = target["url"]
    if not base_url:
        out.error_panel("The Flare container publishes no HTTP port", [
            "Pass the server's address: lil-bench --url http://HOST:PORT --container NAME"])
        return EXIT_SERVER
    try:
        state = server.server_state(base_url, api_key=api_key)
    except Exception as error:  # noqa: BLE001
        return unanswered(out, base_url, error, key_source)
    try:
        described = flare.describe(state, base_url, container_name=target["container"],
                                   log_file=args.server_log or None, docker=docker)
    except (flare.DockerError, OSError) as error:
        out.error_panel("Cannot read the Flare server", [str(error)])
        return EXIT_SERVER
    return described, state


def print_flare(out: Output, described: dict, state: dict, kv_tokens: int) -> None:
    """Server, build, package, startup collectives, GPUs and integrity of a Flare server."""
    block, limits = described["flare"], described["server"]["limits"]
    where = (f"container {described['container_name']}" if described.get("container_name")
             else f"process {described['server']['pid']}" if described["server"].get("pid") else "server")
    out.ok(f"Flare {where} · {described['server']['url']}")
    source = "--max-concurrency" if limits.get("max_num_seqs_source") == "flare_argv" else "package"
    out.ok(f"model {state.get('model_id')} · max_model_len {state.get('max_model_len')} · "
           f"max concurrency {limits.get('max_num_seqs')} ({source}) · KV {kv_tokens:,} tokens")
    nodes = described["server"].get("nodes")
    if nodes:
        out.ok(f"one tensor-parallel group across {nodes['nnodes']} machines; this is node rank {nodes['node_rank']}")
    image = block.get("image") or {}
    if image.get("reference"):
        digest = image.get("digest") or next((d.split("@", 1)[1] for d in image.get("repo_digests") or []), None)
        out.ok(f"Flare {(block.get('revision') or 'revision unknown')[:12]} · image {image['reference']}"
               + (f" ({digest[:19]}…)" if digest else " (no registry digest: a local build)"))
    else:
        out.warn("the Flare image is unknown (no container): pass --container, or run lil-bench with Docker access")
    package = block.get("package") or {}
    publisher = package.get("publisher") or {}
    name = package.get("repository") or package.get("argument") or "unknown package"
    revision = "@" + package["revision"] if package.get("revision") else ""
    commit = f" (commit {package['commit'][:8]})" if package.get("commit") else ""
    signer = (f" · signed by {publisher.get('name')} ({publisher.get('namespace')})"
              + (", verified" if publisher.get("verified") else "") if publisher else " · publisher unknown")
    out.ok(f"package {name}{revision}{commit}{signer}")
    file = package.get("file") or {}
    if file.get("sha256"):
        out.info(f"package file {file['name']} · {file['size']:,} bytes · sha256 {file['sha256'][:16]}…")
    if not package.get("commit"):
        out.info("package commit not named by the server or its download; the site matches the file hash "
                 "with published revisions")
    collectives = block.get("collectives") or {}
    if collectives.get("devices"):
        tuning = collectives.get("tuning") or {}
        out.ok(f"startup collectives ({block.get('log_source')}): "
               + (f"{tuning['graphs']} tuning graphs in {tuning['seconds']} s · " if tuning else "")
               + flare.collective_summary(collectives))
    else:
        out.info(f"startup collectives {collectives.get('status', 'not reported')}: {collectives.get('reason', '')}")
    if described.get("gpu_indices"):
        out.ok(f"GPUs {', '.join(map(str, described['gpu_indices']))} of this machine "
               f"({(block.get('gpus') or {}).get('source')}); only these are recorded")
    else:
        out.warn("the server's GPUs are unknown; every GPU of this machine is recorded")
    for note in described.get("notes") or []:
        out.warn(note)
    code = described["integrity"]
    if code["status"] == "modified":
        out.error_panel("MODIFIED CONTAINER: the result will be flagged", [
            "The container can run other code than its image's flare binary:", "  " + code["reason"]])
    elif code["status"] == "unmodified":
        out.ok(f"container code: {code['reason']}")
    else:
        out.warn(f"container code not verified: {code.get('reason')}")


def check_identity(out: Output, args) -> tuple[int, dict | None]:
    if not args.token:
        return no_token(out, args.site, "LIL_BENCH_TOKEN is not set in this container."), None
    if not TOKEN_FORMAT.match(args.token):
        return no_token(out, args.site, "LIL_BENCH_TOKEN does not look like an identifier (lilb_…)."), None
    try:
        who = upload.whoami(args.site, args.token)
    except upload.UploadError as error:
        if error.status in (401, 403):
            return no_token(out, args.site, f"The identifier was rejected: {error}. It may have been regenerated or revoked."), None
        out.warn(f"cannot verify the identifier now ({error}); the result will be saved and can be uploaded later")
        return 0, {"login": None, "offline": True}
    out.ok(f"uploading as @{who.get('login')}")
    return 0, who


def command_upload(out: Output, args) -> int:
    if not args.file:
        out.line("usage: lil-bench upload <file.json.gz>")
        return 1
    if not args.token:
        return no_token(out, args.site, "LIL_BENCH_TOKEN is not set in this container.")
    payload = Path(args.file).read_bytes()
    if not payload.startswith(b"\x1f\x8b"):
        payload = gzip.compress(payload, compresslevel=9)
    try:
        schema = json.loads(gzip.decompress(payload)).get("schema")
    except (OSError, ValueError):
        schema = None
    path = "/api/bench/collectives" if schema == collectives.SCHEMA else "/api/bench/runs"
    try:
        reply = upload.upload_bytes(args.site, args.token, payload, path=path)
    except upload.UploadError as error:
        out.error_panel("Upload failed", [str(error)])
        return EXIT_UPLOAD
    out.ok(f"uploaded: {reply.get('url')}")
    return 0


def command_run(out: Output, args) -> int:
    profile = PROFILES[args.profile]
    out.line(f"lil-bench {VERSION} · {STANDARD} ({args.profile})", "1")
    identity = None
    if not args.no_upload:
        code, identity = check_identity(out, args)
        if code:
            return code

    out.step("Serving process")
    try:
        api_key, key_source = read_api_key(args)
    except ValueError as error:
        out.error_panel("Cannot read the API key", [str(error)])
        return EXIT_SERVER
    secrets = [api_key] if len(api_key) >= MASK_MIN_LENGTH else []
    out.secrets += secrets
    if key_source:
        out.ok(f"API key from {key_source}")
    docker = flare.Docker.open()
    try:
        target = flare_target(args, docker, api_key)
    except flare.DockerError as error:
        out.error_panel("Cannot pick the Flare server", [str(error)])
        return EXIT_SERVER
    engine = "flare" if target else "vllm"
    described: dict = {}
    selection = None
    if target:
        prepared = prepare_flare(out, args, docker, target, api_key, key_source)
        if isinstance(prepared, int):
            return prepared
        described, state = prepared
        process, nodes, dcp = None, None, None
        serve = {"model": described["server"]["model"], "options": described["server"]["options"]}
        limits = described["server"]["limits"]
        base_url = described["server"]["url"]
        if described["gpus"]:
            selection = {"uuids": described["gpus"], "indices": described["gpu_indices"]}
    else:
        process = server.find_server()
        if not process and not args.url:
            out.error_panel("No vLLM or Flare server found", [
                "lil-bench runs inside a vLLM serving container: docker exec --privileged -it … <container> lil-bench",
                "or beside a Flare server: lil-bench --url http://127.0.0.1:PORT [--container NAME]",
                "Use --url http://127.0.0.1:PORT to measure another server (its command line is then unknown).",
            ])
            return EXIT_SERVER
        serve = server.parse_serve_args(process["argv"]) if process else {"model": None, "options": {}}
        limits = server.serve_limits(serve["options"])
        nodes = server.serve_nodes(serve["options"])
        if nodes and (nodes["node_rank"] or nodes["headless"]) and not args.url:
            out.error_panel("This machine runs a worker rank without an API", [
                f"The server spans {nodes['nnodes']} machines; this one is node rank {nodes['node_rank']}.",
                "Run lil-bench in the container of node rank 0, which serves the API.",
            ])
            return EXIT_SERVER
        base_url = args.url.rstrip("/") or f"http://127.0.0.1:{limits['port']}"
        try:
            state = server.server_state(base_url, api_key=api_key)
        except Exception as error:  # noqa: BLE001
            return unanswered(out, base_url, error, key_source)
        dcp = None
        for key in ("decode-context-parallel-size", "dcp"):
            value = serve["options"].get(key)
            if isinstance(value, str) and value.isdigit():
                dcp = int(value)
    kv_tokens = server_kv_tokens(state, dcp)
    limits.update(max_model_len=state.get("max_model_len"), kv_tokens=kv_tokens or None)
    if target:
        image, code = described["image"], described["integrity"]
        print_flare(out, described, state, kv_tokens)
    else:
        out.ok(f"model {state.get('model_id')} · max_model_len {state.get('max_model_len')} · "
               f"max-num-seqs {limits['max_num_seqs']} ({limits['max_num_seqs_source']}) · KV {kv_tokens:,} tokens")
        if nodes:
            out.ok(f"one tensor-parallel group across {nodes['nnodes']} machines; this is node rank {nodes['node_rank']}")
        image = server.image_identity()
        out.ok(f"image {image.get('alias') or 'unknown'} · assembly {(image.get('assembly_sha256') or '?')[:16]}")
        code = integrity.check(process["pid"] if process else None)
        if code["status"] == "stock":
            out.ok(f"image code matches its build ({code['files_checked']:,} files, {code['scan_seconds']} s)")
        elif code["status"] == "modified":
            out.error_panel("MODIFIED IMAGE: the result will be flagged", [
                "Files differ from this image's build; the benchmark still runs and records what changed:",
                *["  " + line for line in integrity.summary_lines(code)],
                *([f"  … {code['changed_count'] + code['added_count'] + code['removed_count']} files in total"]
                  if code['changed_count'] + code['added_count'] + code['removed_count'] > 12 else []),
            ])
        else:
            out.warn(f"image code not verified: {code.get('reason')}")

    busy = 0.0
    for _ in range(profile["idle_check_s"]):
        try:
            busy = max(busy, server.busy_requests(base_url, api_key=api_key))
        except Exception:  # noqa: BLE001
            break
        time.sleep(1)
    if busy and not args.allow_busy:
        out.error_panel("The server is busy", [f"{busy:.0f} request(s) are running or waiting.",
                                                "Other traffic would distort the measurement; stop it and retry,",
                                                "or pass --allow-busy (the result is then flagged)."])
        return EXIT_SERVER

    plan = build_plan(profile, limits)
    planned = [c for c in plan if c["status"] == "planned"]
    estimate = estimate_seconds(plan, profile)
    out.step(f"Plan: {len(planned)} measurements, about {fmt_duration(estimate)} "
             f"(finishes ≈{datetime.fromtimestamp(time.time() + estimate).strftime('%H:%M')})")
    for line in skipped_lines(plan):
        out.info(f"– not measured: {line}")
    for cell in plan:
        if cell["status"] != "skipped" and cell.get("reason"):
            label = (f"prefill {fmt_ctx(cell['requested_context'])}" if cell["kind"] == "prefill"
                     else f"decode C{cell['concurrency']} @ ctx {fmt_ctx(cell['requested_context'])}")
            out.info(f"· {label}: {cell['reason']}")

    started = datetime.now(timezone.utc)
    indices = selection["indices"] if selection else None
    recorder = telemetry.Recorder(interval=0.5, indices=indices).start()
    server_recorder = telemetry.ServerRecorder(base_url, recorder.t0, names=telemetry.FLARE_SERVER_METRICS
                                               if engine == "flare" else telemetry.SERVER_METRICS,
                                               api_key=api_key).start()
    pcie_recorder = telemetry.PcieRecorder(recorder.t0, indices=indices).start()
    workdir = result_dir()
    run_id = str(uuid.uuid4())
    phases: list[dict] = []
    status = "complete"
    bench_json: dict = {}
    p2p_result: dict = {"status": "not_run"}
    hardware: dict = {}
    cmd: list[str] | None = None
    bench_log_tail = ""
    total_steps = len(planned) + 2
    try:
        out.step(f"[1/{total_steps}] Hardware and PCIe topology")
        hardware = inventory.collect(gpus_selected=selection["uuids"]) if selection else inventory.collect()
        gpus = hardware.get("gpus", [])
        recorder.link_bdfs = list(dict.fromkeys(
            hop["bdf"] for path in hardware["pcie"]["gpu_paths"].values() for hop in path["chain"]))
        out.ok(f"{len(gpus)} × {gpus[0]['name'] if gpus else '?'} · "
               f"{hardware['cpu'].get('lscpu', {}).get('Model name', '?')} · "
               f"{(hardware['memory'].get('mem_total_mib') or 0) // 1024} GiB RAM")
        for gpu in gpus:
            if gpu.get("integrated"):
                memory = gpu.get("memory_total_mib")
                out.info(f"GPU {gpu['index']} {gpu.get('bdf')}: integrated, "
                         f"{memory // 1024 if memory else '?'} GiB memory shared with the CPU")
                continue
            path = hardware["pcie"]["gpu_paths"].get(gpu.get("bdf") or "", {})
            s, pcie = path.get("summary") or {}, gpu.get("pcie") or {}
            switch = f", {s['switches']}" if s.get("switches") else ""
            out.info(f"GPU {gpu['index']} {gpu.get('bdf')}: PCIe Gen{pcie.get('max_gen')} x{pcie.get('max_width')}, "
                     f"{s.get('bridges', '?')} bridges to the root port{switch}")
        for item in hardware.get("tuning", []):
            out.warn(f"GPU {item['gpu']}: {item['detail']}")
        acs = hardware["pcie"].get("acs") or {}
        if acs.get("redirect"):
            out.warn("PCIe ACS redirects peer-to-peer traffic through the CPU on: "
                     + ", ".join(f"{bdf} ({'+'.join(bits)})" for bdf, bits in acs["redirect"].items()))
        elif acs.get("readable"):
            out.ok(f"PCIe ACS: no peer-to-peer redirect on the {len(acs.get('hops_with_acs', []))} ACS-capable ports of the GPU paths")
        elif acs.get("unreadable"):
            out.info("PCIe ACS not readable in this container; run with `docker exec --privileged …` to include it")

        out.step(f"[2/{total_steps}] p2pmark (GPU-to-GPU bandwidth and latency)")
        if args.no_p2pmark:
            p2p_result = {"status": "skipped", "reason": "--no-p2pmark"}
        else:
            p2p_start = time.time()
            p2p_result = run_p2pmark(out, hardware, base_url, workdir, selection, api_key=api_key)
            if p2p_result.pop("ran", False):
                phases.append({"kind": "p2pmark", "name": "p2pmark", "start": p2p_start,
                               "measure_start": p2p_start, "end": time.time()})

        events = workdir / f"{run_id}.events.jsonl"
        output = workdir / f"{run_id}.bench.json"
        log = workdir / f"{run_id}.bench.log"
        cmd = bench_command(base_url, state.get("model_id") or serve.get("model") or "", profile, plan, output, dcp)
        env = {**os.environ, "LLM_BENCH_EVENT_FILE": str(events), "LLM_BENCH_NO_UPDATE_CHECK": "1",
               "LLM_BENCH_CACHE_DIR": str(workdir / "bench-cache"), "TERM": "dumb"}
        for name in ("LIL_BENCH_TOKEN", "LIL_BENCH_API_KEY", "LLM_BENCH_API_KEY"):
            env.pop(name, None)
        if api_key:
            env["LLM_BENCH_API_KEY"] = api_key  # llm_decode_bench's --api-key, kept off its command line
        follower = EventFollower(events, out, total_steps, 2, estimate - 90)
        follower.start()
        with open(log, "w") as log_handle:
            proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
            try:
                returncode = proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                proc.wait(timeout=30)
                raise
            finally:
                follower.stop()
        if output.exists():
            bench_json = json.loads(output.read_text())
        if returncode != 0 or not bench_json:
            status = "failed"
            out.error_panel("The benchmark failed", [f"llm_decode_bench exited with {returncode}; last lines of {log}:"] +
                            ["  " + line for line in log.read_text(errors="replace").splitlines()[-25:]])
        for phase in phases_from_events(read_events(events)):
            phase["name"] = (f"prefill {phase['context']}" if phase["kind"] == "prefill"
                             else f"decode C{phase['concurrency']} @ {phase['context']}")
            phases.append(phase)
        bench_log_tail = log.read_text(errors="replace")[-20000:]
        for leftover in (events, output, log):
            leftover.unlink(missing_ok=True)
    except KeyboardInterrupt:
        status = "interrupted"
        out.warn("interrupted; the partial result is saved but not uploaded")
    finally:
        recorder.stop()
        server_recorder.stop()
        pcie_recorder.stop()

    series = recorder.series()
    limits_per_gpu = [g.get("power", {}) for g in (hardware.get("gpus") or [])]
    link_events = telemetry.link_events(series, telemetry.link_limits(hardware))
    pcie_series = pcie_recorder.series()
    for phase in phases:
        phase["analysis"] = telemetry.analyze_phase(series, phase["measure_start"], phase["end"], limits_per_gpu,
                                                    pcie=link_events, errors_from=phase.get("start"))
        for gpu, rates in zip(phase["analysis"]["gpus"], telemetry.pcie_rates(pcie_series, phase["measure_start"], phase["end"])):
            gpu["pcie_gbps"] = rates
    document = {
        "schema": SCHEMA,
        "standard": STANDARD,
        "profile": args.profile,
        "run_id": run_id,
        "status": status,
        "engine": engine,
        "started": started.isoformat(),
        "finished": datetime.now(timezone.utc).isoformat(),
        "client": {"lil_bench": VERSION, "llm_decode_bench": _bench_version(), "argv": _safe_argv(),
                   "uploader": (identity or {}).get("login"), "note": args.note[:500],
                   "allow_busy": bool(busy and args.allow_busy)},
        "image": image,
        "integrity": code,
        "server": described["server"] if target else {
            "pid": process and process["pid"], "argv": process and server.redact_argv(process["argv"]),
            "environment": server.filtered_environment(process["pid"]) if process else {},
            "model": serve.get("model"), "options": server.redact_options(serve["options"]),
            "limits": limits, "api": state, "url": base_url, **({"nodes": nodes} if nodes else {})},
        **({"flare": described["flare"]} if target else {}),
        "hardware": hardware,
        "plan": plan,
        "results": {"p2pmark": p2p_result, "bench": bench_json, "bench_command": cmd,
                    "bench_log_tail": bench_log_tail},
        "phases": phases,
        "telemetry": series,
        "server_telemetry": server_recorder.series(),
        "pcie_telemetry": pcie_series,
        "analysis": {"overclock": telemetry.overclock_signals(series, hardware.get("gpus") or []),
                     "pcie": telemetry.link_health(link_events)},
    }
    document["summary"] = summarize(document)
    document = scrub(document, secrets)  # e.g. a key the benchmark's log or an environment echoed
    path = save(document, workdir)
    if status == "complete":
        print_summary(out, document)
    out.line()
    out.ok(f"saved {path} ({path.stat().st_size / 1024:.0f} kB)")
    if args.no_upload or status == "interrupted":
        return 0 if status != "failed" else EXIT_BENCH
    try:
        reply = upload.upload_bytes(args.site, args.token, path.read_bytes())
    except upload.UploadError as error:
        out.error_panel("Upload failed", [str(error), "The result is saved; upload it later with:",
                                          f"  docker exec -e LIL_BENCH_TOKEN=… <container> lil-bench upload {path}"])
        return EXIT_UPLOAD
    out.ok(f"uploaded: {reply.get('url')}")
    return 0 if status == "complete" else EXIT_BENCH


def _bench_version() -> str | None:
    try:
        match = re.search(r'^VERSION = "([^"]+)"', BENCH.read_text(errors="replace")[:5000], re.M)
        return match.group(1) if match else None
    except OSError:
        return None


SECRET_ARGS = ("--token", "--api-key")


def _secret_arg(name: str) -> bool:
    """--token or --api-key, also as the abbreviation argparse accepts (--tok)."""
    return len(name) > 2 and any(option.startswith(name) for option in SECRET_ARGS)


def _safe_argv() -> list[str]:
    argv, skip = [], False
    for arg in sys.argv[1:]:
        name, sep, _ = arg.partition("=")
        if skip:
            argv.append("***")
            skip = False
        elif sep and _secret_arg(name):
            argv.append(f"{name}=***")
        elif _secret_arg(arg):
            argv.append(arg)
            skip = True
        else:
            argv.append(arg)
    return argv


def scrub(value, secrets: list[str]):
    """``value`` with every copy of a secret in its strings, keys included, replaced by ``***``."""
    if not secrets:
        return value
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "***")
        return value
    if isinstance(value, dict):
        return {scrub(key, secrets): scrub(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(item, secrets) for item in value]
    return value


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["collectives"]:
        from .collectives.command import main as collectives_main
        return collectives_main(argv[1:])
    args = parse_args(argv)
    out = Output()
    if args.command == "upload":
        return command_upload(out, args)
    if args.command == "inventory":
        print(json.dumps(inventory.collect(), indent=2, default=str))
        return 0
    if args.command == "whoami":
        code, who = check_identity(out, args)
        return code
    return command_run(out, args)


if __name__ == "__main__":
    sys.exit(main())
