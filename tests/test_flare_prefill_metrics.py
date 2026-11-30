import io
import json
import sys
from unittest.mock import patch

import pytest
from rich.console import Console

import llm_decode_bench as bench


def _parse_prometheus_text(text: str) -> dict:
    metrics = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = bench.METRIC_RE.match(line)
        if m:
            name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
            key = f"{name}|{labels}" if labels else name
            metrics[key] = val
    return metrics


SAMPLE_FLARE_BEFORE = """
# TYPE flare_prefill_tokens_total counter
flare_prefill_tokens_total 100000
flare_cache_reused_tokens_total 50000
flare_generated_tokens_total 1000
flare_requests_completed_total 10
flare_active_requests 0
flare_pending_requests 0
flare_retiring_request_slots 0
flare_http_inflight_requests 0
flare_frontend_active_workers 0
flare_free_request_slots 32
flare_total_kv_pages 132517
flare_free_kv_pages 100000
flare_total_kv_tokens 16962176
flare_kv_page_tokens 128
flare_graph_launches_total{kind="prefill"} 40
flare_graph_launches_total{kind="snapshot"} 10
flare_message_checkpoints_total 5
flare_replay_gpu_nanoseconds_total 10000000000
flare_replay_readiness_wait_nanoseconds_total 50000000
flare_speculative_gpu_nanoseconds_total{batch="1",width="8"} 4000000000
flare_speculative_gpu_nanoseconds_total{batch="4",width="8"} 1000000000
"""

SAMPLE_FLARE_AFTER = """
flare_prefill_tokens_total 165534
flare_cache_reused_tokens_total 50001
flare_generated_tokens_total 1500
flare_requests_completed_total 11
flare_active_requests 0
flare_pending_requests 0
flare_retiring_request_slots 0
flare_http_inflight_requests 0
flare_frontend_active_workers 0
flare_free_request_slots 32
flare_total_kv_pages 132517
flare_free_kv_pages 99488
flare_total_kv_tokens 16962176
flare_kv_page_tokens 128
flare_graph_launches_total{kind="prefill"} 45
flare_graph_launches_total{kind="snapshot"} 11
flare_message_checkpoints_total 5
flare_replay_gpu_nanoseconds_total 10940300000
flare_replay_readiness_wait_nanoseconds_total 51500000
flare_speculative_gpu_nanoseconds_total{batch="1",width="8"} 4050000000
flare_speculative_gpu_nanoseconds_total{batch="4",width="8"} 1000000000
"""


def test_flare_metrics_parsing_and_utilization():
    metrics = _parse_prometheus_text(SAMPLE_FLARE_BEFORE)
    assert bench.has_prefill_server_metrics(metrics, bench.ENGINE_FLARE)
    assert bench.extract_metric(metrics, "flare_prefill_tokens_total") == 100000.0
    assert bench.sum_metric(metrics, "flare_speculative_gpu_nanoseconds_total") == 5000000000.0
    assert bench.sum_metric(metrics, "flare_graph_launches_total", 'kind="prefill"') == 40.0
    util = bench.extract_kv_utilization(metrics, bench.ENGINE_FLARE)
    assert util == pytest.approx((132517 - 100000) / 132517, rel=1e-6)


def test_flare_prefill_delta_subtracts_spec_and_allows_multichunk():
    before = bench.prefill_counter_snapshot(
        _parse_prometheus_text(SAMPLE_FLARE_BEFORE), bench.ENGINE_FLARE
    )
    after = bench.prefill_counter_snapshot(
        _parse_prometheus_text(SAMPLE_FLARE_AFTER), bench.ENGINE_FLARE
    )
    delta = bench.counter_delta(after, before)
    evaluated = bench.evaluate_prefill_server_delta(
        delta, bench.ENGINE_FLARE, usage_prompt_tokens=65535, single_request_only=True
    )
    assert evaluated["server_valid"] is True
    assert evaluated["server_prompt_tokens"] == 65534
    assert evaluated["server_cached_tokens"] == 1
    assert evaluated["server_request_prompt_tokens"] == 65535
    assert evaluated["server_prefill_time"] == pytest.approx(0.8903, rel=1e-6)
    assert evaluated["server_tok_per_sec"] == pytest.approx(65534 / 0.8903, rel=1e-5)
    assert evaluated["server_prefill_chunks"] == 5
    assert evaluated["server_snapshot_launches"] == 1
    assert evaluated["server_message_checkpoints"] == 0
    assert evaluated["server_readiness_wait_ms"] == pytest.approx(1.5, rel=1e-6)


def test_flare_prefill_delta_rejects_contaminated_window():
    before = bench.prefill_counter_snapshot(
        _parse_prometheus_text(SAMPLE_FLARE_BEFORE), bench.ENGINE_FLARE
    )
    after = bench.prefill_counter_snapshot(
        _parse_prometheus_text(SAMPLE_FLARE_AFTER), bench.ENGINE_FLARE
    )
    delta = bench.counter_delta(after, before)
    # Concurrent traffic caused prompt tokens to mismatch client's usage_prompt_tokens.
    evaluated = bench.evaluate_prefill_server_delta(
        delta, bench.ENGINE_FLARE, usage_prompt_tokens=32768, single_request_only=True
    )
    assert evaluated["server_valid"] is False
    assert evaluated["server_tok_per_sec"] == 0.0
    assert evaluated["server_invalid_reason"]


def test_build_messages_single_vs_multi_and_cache_key():
    single = bench.build_messages(8192, "doc body", prompt_style="single")
    assert len(single) == 1
    assert single[0]["role"] == "user"
    assert "doc body" in single[0]["content"]
    assert bench.GENERATION_PROMPT in single[0]["content"]

    # Default is single-turn.
    assert bench.build_messages(8192, "doc body") == single

    multi = bench.build_messages(8192, "doc body", prompt_style="multi")
    assert [m["role"] for m in multi] == ["user", "assistant", "user"]
    assert "doc body" in multi[0]["content"]
    assert multi[2]["content"] == bench.GENERATION_PROMPT

    empty = bench.build_messages(0, "", prompt_style="single")
    assert len(empty) == 1
    assert empty[0]["content"] == bench.GENERATION_PROMPT

    assert bench.calibration_template_id("single") != bench.calibration_template_id("multi")


def test_live_prefill_panel_shows_server_tok_s():
    state = bench.TUIState(
        engine=bench.ENGINE_FLARE,
        concurrency_levels=[1, 8],
        context_lengths=[0, 32768],
        prefill_contexts=[8192, 65536],
        prefill_results={
            65536: {
                "ttft": 0.91,
                "tok_per_sec": 72000.0,
                "samples": 2,
                "server_tok_per_sec": 73600.0,
                "server_samples": 2,
            }
        },
    )
    assert bench.has_live_server_prefill(state) is True
    assert bench.live_prefill_panel_width(state) == 40
    panel = bench.render_compact_prefill_panel(state)
    assert "72,000" in panel.renderable
    assert "73,600" in panel.renderable

    # Wide live dashboard renders the srv column in the left PREFILL table.
    buf = io.StringIO()
    con = Console(file=buf, width=180, height=40, force_terminal=False)
    with patch.object(bench, "live_layout_mode", return_value=("wide", 180, 40)):
        con.print(bench.build_display(state))
    rendered = buf.getvalue()
    assert "srv" in rendered
    assert "73,600" in rendered

    # Without server validation, width stays compact and srv column is omitted.
    state_no_srv = bench.TUIState(
        engine=bench.ENGINE_FLARE,
        concurrency_levels=[1, 8],
        context_lengths=[0, 32768],
        prefill_contexts=[8192, 65536],
        prefill_results={
            65536: {
                "ttft": 0.91,
                "tok_per_sec": 72000.0,
                "samples": 2,
            }
        },
    )
    assert bench.has_live_server_prefill(state_no_srv) is False
    assert bench.live_prefill_panel_width(state_no_srv) == 31


def test_primary_summary_prefill_shows_srv_column_when_present():
    decode_results = [
        bench.CellResult(
            concurrency=1,
            context_tokens=0,
            aggregate_tps=441.6,
            per_request_avg_tps=441.6,
            total_tokens=13000,
            wall_time=30.0,
        )
    ]
    prefill_with_srv = {
        8192: {
            "method": "scout_only",
            "ttft": 0.15,
            "prefill_time": 0.15,
            "tok_per_sec": 54020.0,
            "prompt_tokens": 8189,
            "samples": 1,
            "server_tok_per_sec": 57526.0,
            "server_samples": 1,
        },
        65536: {
            "method": "scout_only",
            "ttft": 0.94,
            "prefill_time": 0.94,
            "tok_per_sec": 69729.0,
            "prompt_tokens": 65535,
            "samples": 1,
            "server_tok_per_sec": 71314.0,
            "server_samples": 1,
        },
    }
    buf = io.StringIO()
    con = Console(file=buf, width=180, force_terminal=False)
    bench.print_final_results(
        decode_results,
        concurrency_levels=[1],
        context_lengths=[0],
        console=con,
        prefill_results=prefill_with_srv,
    )
    out = buf.getvalue()
    assert "Primary Summary" in out
    summary_section = out.split("Primary Summary", 1)[1]
    assert "srv" in summary_section
    assert "57,526" in summary_section
    assert "71,314" in summary_section

    # Without server validation, Primary Summary omits the srv column.
    prefill_without_srv = {
        65536: {
            "method": "scout_only",
            "ttft": 0.94,
            "prefill_time": 0.94,
            "tok_per_sec": 69729.0,
            "prompt_tokens": 65535,
            "samples": 1,
        }
    }
    buf2 = io.StringIO()
    con2 = Console(file=buf2, width=180, force_terminal=False)
    bench.print_final_results(
        decode_results,
        concurrency_levels=[1],
        context_lengths=[0],
        console=con2,
        prefill_results=prefill_without_srv,
    )
    summary_section2 = buf2.getvalue().split("Primary Summary", 1)[1]
    assert "srv" not in summary_section2
    assert "69,729" in summary_section2


def test_parse_args_defaults_and_save_results(tmp_path):
    assert bench.VERSION == "0.9.2"
    with patch.object(sys, "argv", ["llm_decode_bench.py", "--port", "8154"]):
        args = bench.parse_args()
    assert args.prefill_metric == "auto"
    assert args.prompt_style == "single"

    with patch.object(sys, "argv", ["llm_decode_bench.py", "--port", "8154", "--prompt-style", "multi"]):
        args_multi = bench.parse_args()
    assert args_multi.prompt_style == "multi"

    args.model = "test-model"
    out_path = tmp_path / "out.json"
    prefill = {
        65536: {
            "ttft": 0.94,
            "prefill_time": 0.94,
            "tok_per_sec": 69729.0,
            "client_tok_per_sec": 69729.0,
            "prompt_tokens": 65535,
            "samples": 1,
            "method": "scout_only",
            "server_method": "prometheus:flare_gpu_prefill",
            "server_tok_per_sec": 71314.0,
            "server_prefill_time": 0.919,
            "server_prompt_tokens": 65534,
            "server_request_prompt_tokens": 65535,
            "server_cached_tokens": 1,
            "server_token_source": "flare_gpu_prefill",
            "server_samples": 1,
            "server_invalid_reason": "",
            "server_prefill_chunks": 5,
            "server_snapshot_launches": 1,
            "server_message_checkpoints": 0,
            "server_readiness_wait_ms": 1.2,
        }
    }
    bench.save_results([], args, str(out_path), prefill_results=prefill, engine=bench.ENGINE_FLARE)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["metadata"]["version"] == "0.9.2"
    assert saved["metadata"]["prompt_style"] == "single"
    sv = saved["prefill"]["65536"]["server_validation"]
    assert sv["tok_per_sec"] == 71314.0
    assert sv["prefill_chunks"] == 5
    assert sv["snapshot_launches"] == 1
    assert sv["message_checkpoints"] == 0
    assert sv["readiness_wait_ms"] == 1.2
