"""Exercise the offline redaction command without a GPU, server or identifier."""

import gzip
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lil_bench import SCHEMA, redact, server, standard, upload  # noqa: E402


@pytest.mark.parametrize("compressed", [False, True])
def test_redact_saved_result(tmp_path, monkeypatch, compressed):
    monkeypatch.delenv("LIL_BENCH_TOKEN", raising=False)
    monkeypatch.setattr(upload, "_request", lambda *a, **kw: pytest.fail("unexpected network request"))
    device = "GPU-12345678-1234-1234-1234-123456789abc"
    other = "GPU-abcdef01-1234-1234-1234-123456789abc"
    report = {
        "schema": SCHEMA, "run_id": "run-1",
        "client": {"argv": ["--container", "example-instance", "--server-log=/private/start.log"]},
        "server": {"environment": {"CUDA_VISIBLE_DEVICES": f"{device},{other}", "OMP_NUM_THREADS": "8"}},
        "hardware": {"pcie": {"nvidia_smi_nvlink": f"GPU 0 ({device})"},
                     "gpus": [{"uuid_hash": "stable-hash"}]},
        "results": {
            "bench": {"startup_diagnostics": {"hostname": "node", "uname": "Linux node 6.1",
                                              "env": {"CUDA_VISIBLE_DEVICES": device}},
                      "results": [{"aggregate_tps": 123.5}]},
            "bench_command": ["/private/bin/python", "/private/bench.py", "--model", "node-model-GPU-FP8",
                              "--output", "/private/cache/run.json"],
            "bench_log_tail": "saved /private/cache/run.json",
        },
        "integrity": {"status": "unmodified"}, "summary": {"decode": [{"tok_s": 123.5}]},
    }
    source, output = tmp_path / "run", tmp_path / "review.json"
    original = upload.compress(report) if compressed else json.dumps(report).encode()
    source.write_bytes(original)
    assert standard.main(["redact", str(source), str(output)]) == 0
    assert source.read_bytes() == original
    if os.name == "posix":
        assert output.stat().st_mode & 0o077 == 0
    text = output.read_text()
    result = json.loads(text)
    assert all(value not in text for value in (device, other, "Linux node", '"node"', "example-instance", "/private/"))
    for key in ("schema", "run_id", "integrity", "summary"):
        assert report[key] == result[key]
    assert result["hardware"]["gpus"] == report["hardware"]["gpus"]
    assert result["results"]["bench"]["results"] == report["results"]["bench"]["results"]
    assert result["results"]["bench_log_tail"] == "saved [redacted]/run.json"
    assert "node-model-GPU-FP8" in result["results"]["bench_command"]
    assert result["server"]["environment"]["OMP_NUM_THREADS"] == "8"
    first, second = result["server"]["environment"]["CUDA_VISIBLE_DEVICES"].split(",")
    assert first != second and first in result["hardware"]["pcie"]["nvidia_smi_nvlink"]
    assert standard.main(["redact", str(source), str(output)]) != 0
    assert output.read_text() == text


@pytest.mark.parametrize("data", [b"invalid", b"[]", b'{"schema":"other"}', gzip.compress(b"{}")[:-3]])
def test_redact_refuses_invalid_input(tmp_path, data):
    source, output = tmp_path / "run", tmp_path / "review.json"
    source.write_bytes(data)
    assert standard.main(["redact", str(source), str(output)]) != 0
    assert not output.exists()


def test_partial_run_without_diagnostics(tmp_path):
    source, output = tmp_path / "run", tmp_path / "review.json"
    report = {"schema": SCHEMA, "results": {"bench_command": None, "bench": {}}}
    source.write_text(json.dumps(report))
    assert standard.main(["redact", str(source), str(source)]) != 0
    assert json.loads(source.read_text()) == report
    assert standard.main(["redact", str(source), str(output)]) == 0
    assert json.loads(output.read_text()) == report


def test_mig_and_missing_hostname():
    uuid = "11111111-2222-3333-4444-555555555555"
    diagnostics = {"hostname": "", "uname": "Linux example-host 6.0"}
    document = {"results": {"bench": {"startup_diagnostics": diagnostics}},
                "server": {"environment": {"NVIDIA_VISIBLE_DEVICES": f"MIG-GPU-{uuid}/1/2,MIG-{uuid}"}}}
    redact.redact(document)
    assert uuid not in json.dumps(document)
    assert "example-host" not in diagnostics["uname"]


@pytest.mark.parametrize("args", [
    ["--cont", "example-instance", "--server-l=/private/log", "--api-key-f", "/private/key"],
    ["--container=example-instance", "--server-log", "/private/log", "--api-key-file=/private/key"],
])
def test_redact_recorded_options(monkeypatch, args):
    # argparse accepts unique prefixes. The saved argv keeps the original spelling.
    parsed = standard.parse_args(args)
    assert parsed.api_key_file == "/private/key" and parsed.server_log == "/private/log"
    monkeypatch.setattr(sys, "argv", ["lil-bench", *args])
    document = {"client": {"argv": standard._safe_argv()}}
    redact.redact(document)
    assert "example-instance" not in json.dumps(document) and "/private/" not in json.dumps(document)


@pytest.mark.parametrize("args", [["--api-key-file", "/private/key"], ["--api_key_file=/private/key"]])
def test_redact_server_key_path_in_argv_and_options(args):
    command = ["flare", "run", "model", "--gpus", "0,1", *args]
    options = server.parse_serve_args(command, command="run")["options"]
    document = {"server": {"argv": server.redact_argv(command), "options": server.redact_options(options)}}
    redact.redact(document)
    assert "/private/key" not in json.dumps(document)
    assert document["server"]["options"]["gpus"] == "0,1"


def test_failed_write_is_retryable(tmp_path, monkeypatch):
    source, output = tmp_path / "input.json", tmp_path / "review.json"
    source.write_text(json.dumps({"schema": SCHEMA}))

    def fail_write(document, stream, **kwargs):
        stream.write("{")
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", fail_write)
        assert standard.main(["redact", str(source), str(output)]) != 0
    assert list(tmp_path.iterdir()) == [source]
    assert standard.main(["redact", str(source), str(output)]) == 0
