"""The serving process and image this container runs.

``lil-bench`` runs through ``docker exec`` in the server's own container, so
the exact vLLM command line and environment are read from ``/proc`` instead
of being reconstructed, and the image identifies itself by its manifest.
The API helpers also read a Flare server, which lil_bench.flare describes.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path

# Whole name segments only: HF_TOKEN is a secret, MAX_TOKENS is not. The same
# rule as the configurator's compose importer.
SECRET = re.compile(r"(^|_)(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|KEY|CREDENTIALS?)($|_)", re.I)
ENV_PREFIXES = (
    "VLLM_", "LIL_", "NCCL_", "CUDA_", "B12X_", "TORCH_", "PYTORCH_", "OMP_", "NVIDIA_",
    "FLASHINFER_", "TRITON_", "UCX_", "GLOO_", "HF_HUB_", "SAFETENSORS_", "LMCACHE_",
)
ENV_NAMES = {"MODEL", "TP", "DCP", "SPECULATOR", "HOST", "PORT"}
# Serving options whose value is a credential: vLLM's --api-key (one or more
# keys) and --hf-token, and any other --*-api-key, --*-token, --*-secret or
# --*-password. File options such as Flare's --api-key-file name a path and stay.
SECRET_OPTION = re.compile(r"(?:^|-)(?:api-key|token|secret|password|passwd|credentials?)$", re.I)
MANIFEST = "/opt/venv/share/lil-runtime/manifest.json"
CONTRACT = "/opt/lil/runtime/image-contract.json"
# vLLM's own default when --max-num-seqs is not given (V1 engine, GPU).
VLLM_DEFAULT_MAX_NUM_SEQS = 256


def read_cmdline(pid: str, proc_root: str = "/proc") -> list[str]:
    try:
        raw = Path(proc_root, pid, "cmdline").read_bytes()
    except OSError:
        return []
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def is_serve_command(argv: list[str]) -> bool:
    if "serve" not in argv:
        return False
    head = " ".join(os.path.basename(a) for a in argv[: argv.index("serve")])
    return bool(re.search(r"\bvllm\b|vllm\.entrypoints|lil-serve|runtime\.launcher", head))


def find_server(proc_root: str = "/proc") -> dict | None:
    """The API server process: the lowest PID whose argv is ``… vllm serve …``."""
    pids = sorted((p for p in os.listdir(proc_root) if p.isdigit()), key=int)
    for pid in pids:
        argv = read_cmdline(pid, proc_root)
        if argv and is_serve_command(argv):
            return {"pid": int(pid), "argv": argv}
    return None


def filtered_environment(pid: int | str, proc_root: str = "/proc") -> dict:
    """Serving-relevant variables of a process, never secrets."""
    try:
        raw = Path(proc_root, str(pid), "environ").read_bytes()
    except OSError:
        return {}
    return filter_environment(item.decode(errors="replace") for item in raw.split(b"\0"))


def filter_environment(items) -> dict:
    """``KEY=value`` items reduced to the serving-relevant variables, never secrets."""
    env = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or SECRET.search(key):
            continue
        if key in ENV_NAMES or key.startswith(ENV_PREFIXES):
            env[key] = value
    return dict(sorted(env.items()))


def secret_option(name: str) -> bool:
    """A serving option (without the leading dashes) whose value is a credential."""
    name = name.replace("_", "-").lower()
    # A recorded serving command can contain an argparse prefix (e.g. --api-k).
    # Avoid matching unrelated options such as --api-server-count or --hf-config-path.
    if len(name) >= 3 and ("api-key".startswith(name) or "hf-token".startswith(name)):
        return True
    return bool(SECRET_OPTION.search(name))


def redact_argv(argv: list[str]) -> list[str]:
    """A serving command with the values of credential options replaced by ``***``.

    Every value up to the next option is masked: vLLM's ``--api-key`` takes
    several keys.
    """
    redacted, masking = [], False
    for arg in argv:
        if masking and not arg.startswith("-"):
            redacted.append("***")
            continue
        masking = False
        name, sep, _ = arg.partition("=")
        if arg.startswith("--") and secret_option(name[2:]):
            redacted.append(f"{name}=***" if sep else arg)
            masking = not sep
        else:
            redacted.append(arg)
    return redacted


def redact_options(options: dict) -> dict:
    """Parsed serving options (``parse_serve_args``) with credential values replaced by ``***``."""
    return {name: "***" if isinstance(value, str) and secret_option(name) else value
            for name, value in options.items()}


def parse_serve_args(argv: list[str], command: str = "serve") -> dict:
    """Model and options of ``vllm serve`` or ``flare run`` (``--a b``, ``--a=b`` and flags)."""
    args = argv[argv.index(command) + 1:] if command in argv else list(argv)
    model = None
    options: dict = {}
    index = 0
    while index < len(args):
        token = args[index]
        if token.startswith("--"):
            name, sep, value = token[2:].partition("=")
            name = name.replace("_", "-")
            if sep:
                options[name] = value
            elif index + 1 < len(args) and not args[index + 1].startswith("--"):
                options[name] = args[index + 1]
                index += 1
            else:
                options[name] = True
        elif model is None:
            model = token
        index += 1
    if model is None and isinstance(options.get("model"), str):
        model = options["model"]
    return {"model": model, "options": options}


def serve_limits(options: dict) -> dict:
    def number(name):
        value = options.get(name)
        try:
            return int(value) if value not in (None, True) else None
        except (TypeError, ValueError):
            return None
    max_num_seqs = number("max-num-seqs")
    return {
        "port": number("port") or 8000,
        "max_num_seqs": max_num_seqs or VLLM_DEFAULT_MAX_NUM_SEQS,
        "max_num_seqs_source": "argv" if max_num_seqs else "vllm_default",
        "max_model_len_arg": number("max-model-len"),
        "tensor_parallel_size": number("tensor-parallel-size") or 1,
        "served_model_name": options.get("served-model-name") if isinstance(options.get("served-model-name"), str) else None,
    }


def serve_nodes(options: dict) -> dict | None:
    """The machines of a server whose tensor-parallel group spans several (``--nnodes`` > 1).

    vLLM runs one process per machine with the same options and its own
    ``--node-rank``; rank 0 serves the API (the others run ``--headless``),
    so lil-bench measures rank 0. None for a single-machine server.
    """
    def number(name, default):
        value = options.get(name)
        try:
            return int(value) if value not in (None, True) else default
        except (TypeError, ValueError):
            return default
    nnodes = number("nnodes", 1)
    if nnodes <= 1:
        return None
    return {"nnodes": nnodes, "node_rank": number("node-rank", 0), "headless": options.get("headless") is True}


def read_json(path: str) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def image_identity(manifest_path: str = MANIFEST, contract_path: str = CONTRACT) -> dict:
    manifest = read_json(manifest_path)
    contract = read_json(contract_path)
    identity = {"manifest": manifest, "contract": contract}
    assembly = manifest.get("assembly") if isinstance(manifest, dict) else None
    if isinstance(assembly, dict):
        identity["assembly_sha256"] = assembly.get("assembly_sha256")
        identity["alias"] = assembly.get("alias")
        identity["channel"] = assembly.get("channel")
    return identity


def api_request(url: str, api_key: str | None = None) -> urllib.request.Request:
    """A GET of the server's API, with ``Authorization: Bearer`` when it has an API key.

    The header is not repeated when the server redirects, so the key never
    reaches another host.
    """
    request = urllib.request.Request(url)
    if api_key:
        request.add_unredirected_header("Authorization", f"Bearer {api_key}")
    return request


def http_json(url: str, timeout: float = 10.0, api_key: str | None = None):
    with urllib.request.urlopen(api_request(url, api_key), timeout=timeout) as response:
        return json.loads(response.read())


def http_text(url: str, timeout: float = 10.0, api_key: str | None = None) -> str:
    with urllib.request.urlopen(api_request(url, api_key), timeout=timeout) as response:
        return response.read().decode(errors="replace")


METRIC_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")


def parse_metrics(text: str) -> list[tuple[str, dict, float]]:
    samples = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE.match(line)
        if not match:
            continue
        labels = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', match.group(2) or ""))
        try:
            samples.append((match.group(1), labels, float(match.group(3))))
        except ValueError:
            continue
    return samples


def metric_sum(samples, name: str) -> float:
    return sum(value for metric, _, value in samples if metric == name)


def kv_capacity(samples) -> dict:
    """KV capacity from vllm:cache_config_info.

    vLLM's own kv_cache_size_tokens is preferred (``kv_tokens_source`` "vllm"):
    it counts every DCP rank, and a hybrid model's layer groups share one block
    pool, so blocks × block size overstates it many times over (86M instead
    of 4.8M tokens for Qwen3.8-Flash-Next TP2). Servers without it get
    blocks × block size, one DCP rank's share (``kv_tokens_source`` "blocks").
    """
    for metric, labels, _ in samples:
        if metric == "vllm:cache_config_info":
            try:
                blocks = int(labels.get("num_gpu_blocks") or 0)
                size = int(labels.get("block_size") or 0)
            except ValueError:
                continue
            capacity = {"num_gpu_blocks": blocks, "block_size": size, "kv_tokens": blocks * size,
                        "kv_tokens_source": "blocks", "cache_config": labels}
            reported = labels.get("kv_cache_size_tokens") or ""
            if reported.isdigit() and int(reported) > 0:
                capacity.update(kv_tokens=int(reported), kv_tokens_source="vllm")
            return capacity
    return {}


def flare_capacity(samples) -> dict:
    """KV capacity from flare_total_kv_tokens: logical tokens of the whole server.

    Flare reports the cache in tokens after compressed storage, already for
    the tensor-parallel group, so it is never multiplied by ranks or DCP.
    """
    names = {name for name, _, _ in samples}
    if "flare_total_kv_tokens" not in names:
        return {}
    capacity = {"kv_tokens": int(metric_sum(samples, "flare_total_kv_tokens")), "kv_tokens_source": "flare"}
    if "flare_kv_page_tokens" in names:
        capacity["kv_page_tokens"] = int(metric_sum(samples, "flare_kv_page_tokens"))
    if "flare_http_request_capacity" in names:
        capacity["http_request_capacity"] = int(metric_sum(samples, "flare_http_request_capacity"))
    return capacity


def server_state(base_url: str, api_key: str | None = None) -> dict:
    """What the API reports: served model, context limit and KV capacity.

    A Flare server describes its package in the model entry's ``flare``
    object (concurrency, prefill chunk, sampling defaults) and has no
    /version endpoint; ``engine`` says which server answered. ``api_key``
    goes with every request (Flare --api-key-file, vLLM --api-key).
    """
    models = http_json(f"{base_url}/v1/models", api_key=api_key)
    entry = (models.get("data") or [{}])[0]
    state = {
        "model_id": entry.get("id"),
        "max_model_len": entry.get("max_model_len"),
        "root": entry.get("root"),
    }
    if isinstance(entry.get("flare"), dict):
        state.update(engine="flare", flare=entry["flare"], version=None)
    else:
        try:
            state["version"] = http_json(f"{base_url}/version", api_key=api_key).get("version")
        except (OSError, ValueError, urllib.error.URLError):
            state["version"] = None
    try:
        samples = parse_metrics(http_text(f"{base_url}/metrics", api_key=api_key))
        state.update(kv_capacity(samples) or flare_capacity(samples))
        state["metrics"] = True
        if "engine" not in state and any(name.startswith("flare_") for name, _, _ in samples):
            state["engine"] = "flare"
    except (OSError, urllib.error.URLError):
        state["metrics"] = False
    return state


def is_flare(base_url: str, api_key: str | None = None) -> bool:
    """The server at ``base_url`` is Flare (its model entry or its metrics say so); False if it does not answer."""
    try:
        entry = (http_json(f"{base_url}/v1/models", timeout=5, api_key=api_key).get("data") or [{}])[0]
        if isinstance(entry, dict) and isinstance(entry.get("flare"), dict):
            return True
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        pass
    try:
        return bool(re.search(r"(?m)^flare_active_requests(?:\{|\s)",
                              http_text(f"{base_url}/metrics", timeout=5, api_key=api_key)))
    except (OSError, ValueError, http.client.HTTPException):
        return False


def own_namespace(pid: int | str, proc_root: str = "/proc") -> bool:
    """The process shares lil-bench's PID namespace: the same container, or both on the host."""
    try:
        return os.readlink(f"{proc_root}/{pid}/ns/pid") == os.readlink(f"{proc_root}/self/ns/pid")
    except OSError:
        return True  # unreadable: assume the old single-container case


# vLLM's running and waiting requests, Flare's active and pending ones.
REQUEST_GAUGES = ("vllm:num_requests_running", "vllm:num_requests_waiting",
                  "flare_active_requests", "flare_pending_requests")


def busy_requests(base_url: str, timeout: float = 5.0, strict: bool = False, api_key: str | None = None) -> float | None:
    """Requests the server is running or has queued.

    ``strict``: None when /metrics does not report the request gauges, so an
    unknown state is not mistaken for an idle server.
    """
    samples = parse_metrics(http_text(f"{base_url}/metrics", timeout=timeout, api_key=api_key))
    if strict and not {name for name, _, _ in samples} & set(REQUEST_GAUGES):
        return None
    return sum(metric_sum(samples, name) for name in REQUEST_GAUGES)
