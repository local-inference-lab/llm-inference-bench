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


@pytest.mark.parametrize("level", ["minimal", "standard", "strict"])
def test_public_copy_preserves_benchmark_display_inputs(tmp_path, monkeypatch, level):
    # Model the public run list, performance charts, topology, timeline and integrity panels.
    report = {
        "schema": SCHEMA, "run_id": "sample", "status": "complete", "profile": "standard",
        "client": {"argv": ["--tok", "old-identifier", "--container", "example-instance"]},
        "hardware": {"gpus": [{"name": "Example", "uuid_hash": "hash", "pcie_gen": 5}],
                     "pcie": {"nvidia_smi_topo": "GPU0 GPU1\nGPU0 X NODE\nGPU1 NODE X"}},
        "server": {"environment": {"HF_TOKEN": "old-secret"}, "model": "org/model",
                   "options": {"tensor-parallel-size": "2", "max-tokens": "8192"},
                   "limits": {"max_model_len": 8192}, "url": "http://192.168.1.9:8000"},
        "flare": {"log": {"text": "startup details"}, "startup": {"kv_tokens": 40960},
                  "collectives": {"profiles": [{"transport": "push"}]}},
        "results": {"bench": {"startup_diagnostics": {"hostname": "example-host"},
                              "event_log": ["prefill start"], "prefill": {"8192": {"tok_per_sec": 4500}},
                              "results": [{"aggregate_tps": 120, "concurrency": 2, "context_tokens": 0}]},
                    "p2pmark": {"status": "skipped", "reason": "insufficient memory"},
                    "bench_log_tail": "Authorization: Bearer example-credential"},
        "summary": {"decode": [{"tok_s": 120}]}, "integrity": {"status": "unmodified"},
        "phases": [{"name": "prefill 8k"}], "telemetry": [{"watts": 240}],
        "pcie_telemetry": [{"width": 16}], "server_telemetry": [{"busy": 2}],
    }
    source, output = tmp_path / "run.gz", tmp_path / "review.json"
    original = upload.compress(report)
    source.write_bytes(original)
    requests = []

    def receive(url, token, data, timeout):
        assert url.endswith("/api/bench/runs")
        requests.append(json.loads(gzip.decompress(data)))
        return {"url": "https://example.test/bench/runs/sample"}

    monkeypatch.setattr(upload, "_request", receive)
    flags = [] if level == "standard" else ["--redact", level]
    assert standard.main(["redact", str(source), str(output), "--level", level]) == 0
    assert not requests
    for path in (source, output):
        assert standard.main(["upload", str(path), "--token", "placeholder", *flags]) == 0
    assert source.read_bytes() == original
    text = output.read_text()
    result = json.loads(text)
    assert requests == [result, result]
    for secret in ("old-secret", "old-identifier", "example-credential"):
        assert secret not in text
    for value in ("example-host", "example-instance", "192.168.1.9"):
        assert (value in text) == (level == "minimal")
    for value in ("startup details", "prefill start", "Authorization: Bearer ***"):
        assert (value in text) == (level != "strict")
    for key in report.keys() - {"client", "server", "flare", "results"}:
        assert result[key] == report[key]
    for key in ("model", "options", "limits"):
        assert result["server"][key] == report["server"][key]
    for key in ("startup", "collectives"):
        assert result["flare"][key] == report["flare"][key]
    assert result["results"]["p2pmark"] == report["results"]["p2pmark"]
    for key in ("prefill", "results"):
        assert result["results"]["bench"][key] == report["results"]["bench"][key]


def test_addresses_and_credentials_preserve_versions_and_pcie():
    document = {"server": {"argv": ["serve", "--api-key", "first", "second"],
                           "options": {"hf-token": "hidden"}, "url": "http://user:pass@[fd01::1]:8000"},
                "client": {"note": "10.1.2.3 100.64.0.10 172.16.3.2 fe80::33 10.1.2 0000:03:00.0 127.0.0.1"}}
    redact.redact(document)
    assert document["server"]["argv"] == ["serve", "--api-key", "***", "***"]
    assert document["server"]["options"] == {"hf-token": "***"}
    assert document["server"]["url"] == "http://***@redacted.invalid:8000"
    assert document["client"]["note"] == "redacted.invalid " * 4 + "10.1.2 0000:03:00.0 127.0.0.1"


def test_collectives_upload_keeps_endpoint_and_measurements(tmp_path, monkeypatch):
    from lil_bench.collectives import SCHEMA as collectives_schema, command

    assert command.parse_args([]).redact == standard.parse_args([]).redact == "standard"
    assert command.parse_args(["--redact", "strict"]).redact == "strict"
    source = tmp_path / "collectives.json"
    results = {"fabric": {"bandwidth": 65.2}}
    source.write_text(json.dumps({"schema": collectives_schema, "results": results,
                                  "environment": {"CUDA_VISIBLE_DEVICES": "GPU-11111111-2222-3333-4444-555555555555"}}))

    def receive(url, token, data, timeout):
        assert url.endswith("/api/bench/collectives")
        document = json.loads(gzip.decompress(data))
        assert document["results"] == results and document["environment"]["CUDA_VISIBLE_DEVICES"] == "[device-0]"
        return {}

    monkeypatch.setattr(upload, "_request", receive)
    assert standard.main(["upload", str(source), "--token", "placeholder"]) == 0


@pytest.mark.parametrize("data", [b"invalid", b'{"schema":"other"}', gzip.compress(b"{}")[:-3]])
def test_invalid_upload_never_falls_back_to_original(tmp_path, monkeypatch, data):
    source = tmp_path / "run"
    source.write_bytes(data)
    monkeypatch.setattr(upload, "_request", lambda *a, **kw: pytest.fail("unexpected network request"))
    assert standard.main(["upload", str(source), "--token", "placeholder"]) == standard.EXIT_UPLOAD
    with pytest.raises(SystemExit):
        standard.main(["upload", str(source), "--redact", "none"])


@pytest.mark.parametrize("option", ["--api-k", "--api_ke", "--hf-tok", "--hf_t"])
def test_abbreviated_server_credentials(option):
    argv = ["vllm", "serve", "org/M", option, "example-value", "--max-num-batched-tokens", "8192",
            option + "=example-value", "--api-server-count", "2"]
    report = {"server": {"argv": argv, "options": server.parse_serve_args(argv)["options"]}}
    redact.redact(report, "minimal")
    assert "example-value" not in json.dumps(report)
    assert report["server"]["options"]["max-num-batched-tokens"] == "8192"
    assert report["server"]["options"]["api-server-count"] == "2"


@pytest.mark.parametrize("option", ["--api-key-f", "--api_key_fi"])
def test_abbreviated_server_key_file(option):
    argv = ["flare", "run", "org/M", option, "/private/key", option + "=/private/key"]
    report = {"server": {"argv": argv, "options": server.parse_serve_args(argv, command="run")["options"]}}
    redact.redact(report, "minimal")
    assert "/private/key" in json.dumps(report)
    redact.redact(report)
    assert "/private/key" not in json.dumps(report)
