# Changelog

## 0.9.2 - 2026-11-30

### Flare GPU prefill metrics, live `srv` column, and chunk-safe single-turn prompts

- **Flare Prometheus prefill validation (`Server tok/s`)**:
  - Scrapes Flare's Prometheus prefill counters (`flare_prefill_tokens_total`,
    `flare_replay_gpu_nanoseconds_total`, `flare_speculative_gpu_nanoseconds_total`,
    and `flare_graph_launches_total{kind="prefill"|"snapshot"}`) to report
    pure GPU cold-prefill throughput alongside client `prompt_tokens / TTFT`,
    with contamination checks against `usage.prompt_tokens`.
  - Works across all three prefill paths: integrated decode scouts, scout-only
    extra contexts (`--prefill-contexts`), and `--standalone-prefill` /
    `--prefill-only`.
  - Stores Flare prefill diagnostics under `prefill.<ctx>.server_validation` in
    the output JSON (`prefill_chunks`, `snapshot_launches`,
    `message_checkpoints`, `readiness_wait_ms`), plus `client_tok_per_sec` and
    `metadata.prompt_style`.
  - Computes live and per-cell Flare KV utilization from
    `(flare_total_kv_pages - flare_free_kv_pages) / flare_total_kv_pages`, and
    waits for `flare_retiring_request_slots`, `flare_http_inflight_requests`,
    and `flare_frontend_active_workers` to drain cleanly between prefill
    samples.
- **`--prefill-metric` default `auto` and `srv` column in TUI + Primary Summary**:
  - `--prefill-metric` now defaults to `auto` (client `prompt_tokens / TTFT` as
    the headline plus automatic Prometheus `Server tok/s` validation whenever
    `/metrics` is available). Pass `--prefill-metric client` to skip server
    prefill validation or `--prefill-metric prometheus` to use server counters
    as the headline.
  - The live TUI `PREFILL` panel now displays a `srv` column in wide mode
    (`ctx | TTFT | tok/s | srv | N`, widening automatically when server prefill
    metrics are present) and `tok/s (gpu srv)` in compact panels.
  - The bottom `Primary Summary -> Prefill tok/s` table also includes the `srv`
    column whenever server prefill validation is available.
- **Single-turn prompts (`--prompt-style single|multi`, default `single`)**:
  - Context prompts now place the reference document and question in a single
    `user` message by default instead of the legacy 3-message
    `user/assistant/user` sequence, avoiding artificial multi-turn
    message-boundary checkpoint splits during cold prefill benchmarks.
    `--prompt-style multi` restores the legacy layout.
- **Two-point affine token calibration & chunk-safe Flare targeting**:
  - Estimate-mode token calibration now fits `wrapper_tokens + body_chars / chars_per_token`
    with a two-point probe so long contexts do not drift from chat-template
    overhead (cached per engine, model, and prompt style).
  - On Flare servers exposing CPU-only `/v1/messages/count_tokens`, each
    context bucket (`>= 1024`) is refined in 1–2 quick calls to `ctx - 4`
    tokens so unique per-sample prefixes never spill past power-of-2 prefill
    chunk boundaries (8K / 16K / 64K / 128K).

## lil-bench 1.7.1 - 2026-11-04

### Servers with an API key

- `--api-key-file PATH`, or `LIL_BENCH_API_KEY` in the environment, measures a
  server started with an API key (Flare `--api-key-file`, vLLM `--api-key` or
  `VLLM_API_KEY`). The key is never taken on the command line, where every
  process list shows it: `--api-key VALUE` is refused.
- lil-bench sends it as `Authorization: Bearer` with its own requests
  (`/v1/models`, `/version`, `/metrics`, the idle checks and the server
  telemetry), never after a redirect, and hands it to `llm_decode_bench` as
  `LLM_BENCH_API_KEY`, now the default of its `--api-key` (also for
  `--tool-eval`, which passes it on as `TOOL_EVAL_API_KEY` only).
- A missing or refused key is named as such instead of "The server does not
  answer".
- The key is never recorded or uploaded: the values of `--api-key`,
  `--hf-token` and other `--*-api-key`, `--*-token`, `--*-secret` or
  `--*-password` options in the recorded vLLM or Flare command and its options
  become `***` (a `--api-key-file` path stays), any other copy of the key in
  the result or the terminal output is masked, and `llm_decode_bench` no
  longer records secret-named variables such as `VLLM_API_KEY` in its startup
  diagnostics.

## lil-bench 1.7 - 2026-11-04

### Flare servers

- `lil-bench --url http://127.0.0.1:PORT` measures a Flare server from beside
  its container (Flare images hold only the `flare` binary). Without `--url`
  it takes the only Flare container or `flare run` process on the machine;
  `--container NAME` names one, `--server-log FILE` supplies the startup log
  of a server outside Docker.
- The result says `"engine": "flare"` (vLLM runs now say `"vllm"`) and carries
  a `flare` block: image reference, registry digests and OCI revision label
  (the Flare git revision), the `flare run` command, the `/v1/models` package
  limits, the package (signed source repository, publisher and signing key,
  Hugging Face revision and commit when the log or `hf download` metadata
  names them, SHA-256 of the package file), startup steps and KV capacity,
  and the startup collective choices as logged per tuning group and graph,
  with decoded b12x profile names (modes 0 and 1 are shared by all-reduce and
  all-gather and keep both readings). Of the startup log only the recognized
  lines are stored: step results, the publisher disclosure, package and
  startup tuning lines.
- Only the server's GPUs are recorded (NVML process list, else the container's
  devices and `--gpus`): inventory, `nvidia-smi topo` matrices, clocks, PCIe
  traffic and p2pmark. Server telemetry samples Flare's counters.
- Integrity for Flare: entrypoint, mounts and changed files over `/usr/local`,
  and loader hooks of the container; the site checks the image digest
  against the published Flare releases.

## lil-bench 1.5 - 2026-10-27

### Collective diagnostics (`lil-bench collectives`)

- New subcommand that measures the PCIe fabric of one tensor-parallel group
  (pairwise, all-to-all, ring, fan-out and incast peer reads and writes) and
  every FlashInfer/b12x all-reduce transport at every launch configuration of
  its joint tuner against NCCL, reports the fastest transport per message size,
  the crossovers, the tuner's loss and unstable cells, and uploads one
  `lil-collectives-result/1` document to `/api/bench/collectives`.
- `docker/collectives/`: the `ghcr.io/local-inference-lab/lil-collectives`
  image (PyTorch, cuda-python, CUTLASS DSL, a FlashInfer source tree, p2pmark).
- `lil-bench upload` sends collectives results to their own endpoint.

## 0.8.0 - 2026-10-13

### Scheduler tests (`--scheduler`)

- New mode `--scheduler SCENARIOS` (comma-separated, or `all`) that exercises
  the serving engine's scheduler from the outside and gives every scenario a
  verdict: PASS, FAIL (a check failed), STALLED, WEDGED, SKIPPED (does not fit
  the server, with the reason) or ERROR. Exit code 2 when any scenario fails,
  1 when the run cannot start, so it works as a regression gate. Scenarios:
  - `arrivals`: decode streams while unique long prompts arrive periodically;
    decode tok/s inside and outside the prefill windows, gaps between streamed
    chunks (p50/p99/max), arrival TTFT.
  - `burst`: more long prompts at once than running slots / prefill lanes;
    every request must finish; TTFT in send order and FCFS order inversions.
  - `agents`: token-ID agent conversations (exact response token IDs on vLLM)
    that outgrow the KV pool; per-minute running, waiting, KV, preemptions,
    prefix-cache hits, turn latency and TTFT; every turn must succeed.
  - `short-under-long`: Poisson short requests alone, then while long prompts
    prefill; short TTFT baseline vs under load vs during a long prefill.
  - `overload`: closed-loop capacity probe, open-loop arrivals at a multiple of
    it, drain; queue depth, waiting by reason, TTFT growth, drain time, probe
    before and after; timeouts and transport errors fail it.
  - `abort-storm`: waves of requests cancelled in prefill, cancelled in decode
    or completed; the server must report idle after every wave and serve a
    probe afterwards.
  - `soak-mix`: long mixed traffic, 1k-160k token prompts and optionally
    (`--sched-soak-images`, needs Pillow) chat requests with 1-10 generated
    images up to 6000x4000; no request may fail.
- `/metrics` is sampled every `--sched-metrics-interval` seconds (vLLM and
  SGLang names): running, waiting, waiting by reason, KV usage, preemptions,
  prompt / generation / finished counters, prefix-cache and external
  prefix-cache counters, the LIL scheduler's prefill compute share, prefill
  backlog and compute seconds, and the TTFT, queue-time, prefill-time,
  inter-token-latency and end-to-end histograms (mean and p50/p90/p99 per
  scenario).
- Stall watchdog: requests in flight (client) or running / waiting (server)
  with no streamed token, no finished request and no movement of the server's
  progress counters for `--sched-stall-seconds` (90) is a stall; after
  `--sched-stop-after-stall` (120) the scenario is stopped as WEDGED and the
  remaining scenarios are skipped. Without `/metrics` it uses client-side
  progress only.
- Scenarios size themselves from `max_model_len`, the KV pool and the
  running-request limit (SGLang `/get_server_info`, the `--max-num-seqs` of a
  local vLLM process, or `--sched-max-running`). Prompts are unique random
  token-ID sequences from the server's `/tokenize` (exact lengths, no prefix
  hits), padding text without it.
- `--sched-ab-fairness off,0.4` (`off`, `auto` or a share): A/B on one running
  vLLM server through its dev endpoint `/prefill_fairness`
  (`VLLM_SERVER_DEV_MODE=1`), arms interleaved ABBA over `--sched-ab-rounds`,
  the policy recorded with every run and restored at the end; the report adds
  every headline metric per arm (mean, min-max).
- `--output` holds `metadata.mode: "scheduler"`, the detected server limits and
  fairness policy, per scenario its checks, headline and detailed metrics,
  server summary, stalls, notes and the `/metrics` time series, the A/B
  summary and a methodology entry per scenario. The `--api-key` value is
  redacted from the recorded argv.

## 0.7.9 - 2026-10-07

### Mixed prefill + decode: TTFT under decode load and what the prefill costs

- New phase `--mixed-prefill-contexts 32k,128k`, run after the other phases
  (`--mixed-only` runs only this phase). Per context C: a unique prompt of C
  tokens is streamed alone on an idle server (TTFT alone); then
  `--mixed-decode-streams` (8) background streams decode unique
  `--mixed-decode-prompt-tokens` (2048) prompts with `max_tokens`
  `--mixed-decode-max-tokens` (1024, `ignore_eos`), each restarting at once when
  its request finishes; after `--mixed-warmup-seconds` (20 s) another unique
  prompt of C tokens arrives (TTFT under load), and the background keeps
  running `--mixed-window-seconds` (10 s) after its first token.
  `--mixed-arrival-max-tokens` (16) is the long prompt's `max_tokens`.
- Reported per context: `ttft_alone_s`, `ttft_under_load_s`, `slowdown`, prompt
  tokens from `usage.prompt_tokens`, prefill tok/s of both requests, and the
  background decode tok/s in the window before the arrival, during its prefill
  (send to first token) and in the window after its first token, plus a 1 s
  timeline and the errors of every request. Background tokens come from the
  increase of `usage.completion_tokens` per chunk (continuous usage stats), so
  chunks that carry several tokens (MTP / speculative decoding) count fully.
- Prompts reuse the calibrated filler text with a unique leading tag per
  request, so none hits the prefix cache. One prefill of `min(8k, C)` warms the
  server before the first context. Contexts that exceed `max_model_len` or the
  KV budget are skipped with the reason, and so are all contexts when the
  background streams plus the arriving prompt exceed the server's running
  request limit (the arrival would queue and measure admission, not prefill). The decode request settings
  (`--temperature`, `--forced-token-id`, `--respect-eos`, loop detection)
  apply to the background streams.
- `--output` has a new `mixed_prefill` section keyed by context, the settings
  in `metadata.mixed_prefill`, `metadata.mixed_only` and a methodology entry.
  The final report prints a Phase 4 table and repeats it in the primary
  summary; `--display-mode plain` prints one line per context as it finishes,
  and the live dashboard shows the current step and background tok/s.
  lil-bench's standard run does not include the phase.

## 0.7.8 - 2026-10-06

### lil-bench 1.4: DGX Spark (GB10) and servers across several machines

- A GB10 GPU (DGX Spark) is recorded with `"integrated": true` and
  `"unified_memory": true`. NVML reports no memory of its own for it, so
  `memory_total_mib` is the host's `MemTotal`, which the CPU and the GPU share.
  Its PCIe fields (`pcie.max_gen`, `max_width`, `current_gen`, ...) are null,
  it gets no entry in `pcie.gpu_paths`, and its link is never reported as a
  PCIe downgrade: the GPU sits on the CPU package, not in a slot. Discrete
  GPUs are recorded exactly as before.
- p2pmark on one GPU whose free memory NVML cannot read is skipped as a single
  GPU ("single GPU: nothing to measure between GPUs"), not as "free GPU memory
  is unknown". `--no-p2pmark` is unchanged.
- A server whose tensor-parallel group spans several machines (`--nnodes` > 1
  in its command line) adds `server.nodes` to the result:
  `{"nnodes": 2, "node_rank": 0, "headless": false}`. The field is absent
  for a single-machine server. lil-bench measures node rank 0, which serves
  the API; on a worker rank (`--node-rank` > 0 or `--headless`) it stops and
  says to run it in the rank-0 container.

## 0.7.7 - 2026-10-04

### tool-eval-bench: tool-calling quality with the leaderboard settings

- New mode `--tool-eval` runs
  [tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) (MIT)
  against the server the bench targets, with the community leaderboard
  settings: `--hardmode --seed 42 --temperature 0 --parallel 4 --max-turns 30
  --timeout 600`, backend label `vllm`. `--host`/`--port` become `--base-url
  http://<host>:<port>/`, `--model` (or the first served model) its `--model`,
  and `--api-key` travels in its environment. `--tool-eval-seed`,
  `--tool-eval-temperature`, `--tool-eval-parallel`, `--tool-eval-max-turns`,
  `--tool-eval-timeout` and `--[no-]tool-eval-hardmode` change single settings;
  `--tool-eval-args` appends other tool-eval-bench options, such as
  `--scenarios` for a short subset. A run with changed settings is reported as
  custom, not as leaderboard settings.
- tool-eval-bench stays an external program. The first run installs the pinned
  commit `570951a7` (version `2.7.1.dev14+g570951a77`, 69 + 23 Hard Mode
  scenarios) from GitHub into its own venv under
  `~/.cache/llm_decode_bench/tool-eval-bench/<commit>/` (or
  `LLM_BENCH_CACHE_DIR`); the environment that runs the bench, in the serving
  images the server's venv, is never modified. `--tool-eval-ref` /
  `LLM_BENCH_TOOL_EVAL_REF` select another commit, tag or branch,
  `LLM_BENCH_TOOL_EVAL_REPO` a mirror, and `--tool-eval-bin` an existing
  install. Without network access the run stops with an error that says so.
- The report shows one line per finished scenario, then the score and rating,
  pass/partial/fail counts, pass rate, completion rate, safety warnings, the
  per-category table, the Hard Mode capabilities and the scenarios that did
  not pass. `--output` holds the summary (`tool_eval`) and tool-eval-bench's
  JSON as written (`tool_eval_raw`); `<output>.tool-eval/` keeps its
  `run.json`, progress events, Markdown report and SQLite database. A failed
  run still writes `--output` with `tool_eval.error` and exits with code 1.
- Validated on GLM-5.3-Flash NVFP4 TP4 (4× RTX PRO 6000 Blackwell): 91/100
  median over 12 runs (86–93), about 85 s per run. `--tool-eval` and the
  leaderboard command run directly give the same config fingerprint, and their
  scores differ less than the run-to-run noise of `--parallel 4`.

## 0.7.6 - 2026-10-02

### needle-checksum profile

- New built-in profile `needle-checksum` (aliases `needle`, `checksum`,
  `checksum-3332`): logprobz's GLM-5.3-Flash checksum probe, rebuilt exactly.
  One 8K-token prompt (three `CANONICAL FACT` values among 291 inert records)
  is sent 500 times at concurrency 8 and temperature 0. The answer is
  `ALPHA + 2*BETA + 3*GAMMA = 3332`, submitted through one `submit_context_check`
  tool call. Identical greedy requests should all agree, so the wrong-answer
  rate measures the serving stack's numerical stability.
- New scorer `needle_checksum` with labels `NEAR_MISS` (3330, the model's known
  last-digit slip), `WRONG_SUM`, `WRONG_FACTS` and `FAIL`.
- Completion-stats requests now collect streamed `tool_calls` deltas and pass the
  joined calls to the scorer. Tool-call tokens count toward TTFT and streaming
  progress.
- Reference results on GLM-5.3-Flash TP4 (4× RTX PRO 6000 Max-Q), at C8:
  QAD with b12x W4A4 has 6.0% wrong answers, QAD with W4A16 0% (with BF16 or
  FP32 router weights), and the pre-QAD checkpoint with W4A16 18.0%.

## 0.7.5 - 2026-09-30

### lil-bench 1.3.2: KV capacity of hybrid models

- The KV capacity comes from vLLM's own `kv_cache_size_tokens` in
  `vllm:cache_config_info` when the server exports it (vLLM #42206; current
  Karmic Kraken images do). Hybrid models such as Qwen3.8-Flash-Next share one
  block pool across their layer groups, so the old `num_gpu_blocks × block_size`
  overstated the capacity many times over: a Qwen3.8-Flash-Next TP2
  run showed 86M KV tokens where the server holds 4.8M, and TP4 100M instead
  of 6.5M. That number is shown at the start of the run and decides which
  decode cells are skipped for capacity.
- `kv_cache_size_tokens` already counts every DCP rank, so it is not multiplied
  by the DCP size again. Servers without it keep the old per-rank
  `num_gpu_blocks × block_size × DCP` rule, in lil-bench and in
  `llm_decode_bench.py`'s own KV budget.

## 0.7.4 - 2026-09-28

### lil-bench 1.3.1: p2pmark on every run, no false PCIe recovery warnings

- p2pmark is sized from its footprint measured next to vLLM: a ~560 MiB CUDA
  context per GPU, ~0.4 GiB more for the NCCL all-reduce comparison, and one
  copy buffer per GPU in the all-to-all test (the old estimate was 850 MiB
  plus four buffers). It must leave 256 MiB free on every GPU; when only the
  copy and latency tests fit, the all-reduce comparison is left out and the
  result says why. Buffers go down to 4 MiB.
- p2pmark starts only while the server reports no running or waiting
  requests, checked right before every launch; a server whose request counts
  cannot be read counts as busy, and with `--allow-busy` a busy server gets no
  p2pmark. It is checked every 0.1 s and killed if the server gets a request or
  a GPU falls below 128 MiB free, so the memory goes back to the server instead
  of the server hitting CUDA out-of-memory.
- When p2pmark cannot run, typically on every run after the first because
  vLLM keeps the ~600 MiB per GPU it grows into under load, the result of an
  earlier run on the same GPUs, driver, P2P and ACS settings since the last
  boot is reused from the saved results and marked `reused` (run, time,
  reason). Without one, the skip reason gives the free and needed memory of
  the fullest GPU and what to do.
- PCIe telemetry no longer reports a link "recovery" when an idle Gen1 link
  ramps up to full speed with the P-state as load starts, or drops back when
  idle: NVML's L0-to-recovery counter counts every link speed change.
  Retraining at a steady P-state, replays and correctable errors are still
  reported, now also when they fall between the last sample before a phase
  and its first one; the 16-bit recovery counter's wraparound no longer gives
  negative counts. A link that falls below its maximum generation or width
  under load is reported as `pcie_downgrade`; one that never reaches its
  maximum under load is reported once per GPU in `analysis.pcie`. The maximum
  is NVML's, capped by the upstream port (NVML reports x16 for a card in an x8
  slot).
- Cells above `--max-num-seqs` say that the server runs at most that many
  requests at once and that this is expected for the configuration; the plan
  lists them once per reason.
- `llm_decode_bench.py`: `run_p2pmark_diagnostic` takes an `abort` callback
  that kills the p2pmark process (status `aborted`) and `extra_env` for it
  (lil-bench sets `NCCL_DEBUG=WARN` so an NCCL failure names its CUDA error).

## 0.7.3 - 2026-09-27

### lil-bench 1.3: PCIe ACS

- Records the ACS capability and control bits of every port on the GPUs'
  PCIe paths and each port's IOMMU group. Request/completion redirect means
  GPU peer-to-peer traffic is routed through the CPU root complex; the run
  reports it, and the site flags it. Reading ACS needs `docker exec
  --privileged` (CAP_SYS_ADMIN for extended PCI config space); without it ACS
  is reported as unknown and everything else is measured.

## 0.7.2 - 2026-09-27

### lil-bench 1.2: flags modified images

- Before measuring, lil-bench re-hashes every code file of the container (the
  venv, torch, triton, the LIL launcher and bench) and compares it with the
  manifest the image build recorded (`runtime-files.json.gz`). It reports
  changed, added and removed files (with the text of changed sources), bind
  mounts over the code, foreign `PYTHONPATH`/`LD_PRELOAD`-style hooks in the
  server process, package version changes, and whether a file changed after
  the server started. The run continues and the result is flagged; the site
  verifies the manifest hash against the release and shows diffs.

## 0.7.1 - 2026-09-27

### lil-bench 1.1: server, host and PCIe traffic over time

- lil-bench samples vLLM's Prometheus counters every second (generated and
  prompt tokens, running and waiting requests, KV cache usage, speculative
  acceptance, preemptions, prefix cache) and the host CPU load and temperature,
  stored as `server_telemetry`.
- PCIe traffic per GPU comes from `nvidia-smi dmon -s t` (MB/s, one value per
  second) as `pcie_telemetry`; each phase reports mean and peak rx/tx GB/s.
  NVML's PCIe byte counters are 32-bit and wrap within one sample at GB/s,
  so they are not used; the NVML replay, correctable-error and recovery
  counters are sampled and each phase reports their increase.

## 0.7.0 - 2026-09-26

### Standardized container benchmark with upload (`lil-bench`)

- New `lil_bench` package and `lil-bench` launcher. Run inside a Karmic Kraken
  container (`docker exec -it -e LIL_BENCH_TOKEN=lilb_… <container> lil-bench`),
  it reads the exact vLLM command line and serving environment from `/proc`,
  identifies the image by its runtime manifest, and refuses to start while the
  server has other requests.
- Standard matrix `standard/1`: p2pmark with buffers that fit next to the
  loaded model (else skipped with the reason), standalone prefill at 32k and
  128k, decode at C1/C8/C16 with 0, 64k and 128k context. Cells beyond
  max_model_len, `--max-num-seqs` or the KV cache are skipped and listed.
- Records GPUs (part number, VBIOS, power and clock limits, clock offsets),
  the PCIe path of every GPU (root port, switch ports, link speed and width,
  sampled again under load), CPU, memory and board, without serial numbers.
- Samples every GPU twice a second through NVML: SM/memory clocks, power,
  temperature, utilization, PCIe link, and clocks event (throttle) reasons.
  Each phase gets a verdict (ok, power capped, thermal, hardware slowdown);
  clocks above the rated maximum are reported.
- Saves the result to `/cache/lil-bench` and uploads it to
  docker.local-inference-lab.ai (identifier from `/bench/token`); without an
  identifier it stops with instructions before measuring. `lil-bench upload`
  retries a saved result; `--no-upload` measures locally; `--profile quick`
  tests the setup in a few minutes.
- `llm_decode_bench.py`: `LLM_BENCH_EVENT_FILE` receives every event line
  with its wall-clock time plus a `cell end` event, so external tools can align
  telemetry with phases; `LLM_BENCH_NO_UPDATE_CHECK=1` skips the self-update
  prompt for pinned copies.

## 0.6.2 - 2026-09-06

### Tagged release of guarded decode measurements

- Publishes the default exact-repetition guard, failed-stream invalidation,
  request-specific SGLang cancellation, scheduler-drain checks, and interactive
  model-output viewer as a versioned release.
- The benchmark reports invalid decode cells as errors, retains bounded
  diagnostics in JSON, and leaves summary throughput `null` for those cells.
- Runtime behavior, CLI defaults, sampling parameters, and result schemas are
  unchanged from 0.6.1. The version and release documentation identify the
  downloadable package; the 0.6.0 and 0.6.1 entries describe its functional changes.

## 0.6.1 - 2026-09-06

### Failed decode streams invalidate throughput

- A disconnected or failed stream invalidates its sustained or request-count
  decode cell, including failures before warmup completes. Tables show `ERROR`,
  JSON retains the failure reason, and summary throughput is `null`.
- Missing measurement timestamps cannot raise a secondary exception or turn a
  failed request into a zero-throughput result. Scheduler drain checks remain
  active before another cell starts.
- Regression tests exercise early disconnection, request-count warmup and
  measurement errors, terminal output, and JSON reports.

## 0.6.0 - 2026-09-06

### Decode repetition guard and output preview

- Sustained and request-count decode cells check reasoning and content per
  request for sustained exact repetition by default, including their warmups.
  Four identical cycles spanning at least 4096 Unicode characters invalidate
  the cell: tables show `ERROR: loop` instead of throughput. The existing
  targeted SGLang abort and scheduler-drain boundaries remain active.
- JSON retains bounded repetition evidence and invalid cells; summary speeds
  are `null` for those cells. `--no-loop-detection` permits deliberate repetitive
  workloads without changing their sampling parameters. Detection is a bounded
  exact-text heuristic, not a semantic correctness verdict.
- The `o` key opens a bounded model-output panel in the decode dashboard.
  Space freezes its snapshot, PageUp/PageDown navigate history, End restores
  live scrolling, and `[`/`]` select a worker without interleaving responses.
  Preview controls do not pause the request reader or create inference work.
- Regression tests cover threshold and fragment-boundary behavior, per-request
  and per-channel isolation, concurrent cancellation, report/resume handling,
  terminal key parsing, bounded history, and compact dashboard rendering.

## 0.4.34 - 2026-09-03

### SGLang verifier rates use matched metric snapshots

- SGLang speculative decode now derives verifier steps per second from each
  matched generation-throughput and acceptance-length metric snapshot, then
  reports the median interval rate.
- The final acceptance-length gauge is no longer applied to the complete
  measurement window. That gauge describes only a recent scheduler interval
  and can otherwise make a stable verifier path appear to vary with the final
  generated tokens.

## 0.4.33 - 2026-09-03

### Decode cells require scheduler isolation

- Duration-based SGLang measurements now send a targeted `/abort_request` for
  the request id returned by the OpenAI stream when the timing window closes.
  Closing an HTTP stream alone can leave SGLang generating briefly after the
  client has discarded the request.
- Every decode cell now starts and finishes with a metrics-backed scheduler
  drain barrier. A server that does not reach zero running and queued requests
  fails the cell instead of silently measuring a higher effective concurrency.
- The abort is request-specific; the benchmark never uses SGLang's
  `abort_all` operation and therefore does not cancel unrelated traffic.

## 0.4.32 - 2026-09-01

### Consistency profiles no longer pin sampling

- Reverted the `temperature 0.6` / `top_p 0.95` defaults that 0.4.31 added to `estonia`, `estonia-v1`, `estonia-long` and `hotel-lights`. These profiles again run on the server/model default unless `--completion-stats-temperature` / `--completion-stats-top-p` are given. The effective values (or `None`) stay recorded in result metadata and in the Configuration panel, and `--completion-stats-seed` remains available for reproducible resamples.

## 0.4.31 - 2026-09-01

### Answer scoring rewrite for the consistency profiles (estonia, hotel-lights)

Both scorers could report a pass without the model having answered:

- `estonia` applied `\bestonia\b` to the last non-empty line, so an answer that concluded **Latvia** but mentioned Estonia in a contrast or parenthetical passed, and — because an empty visible answer fell back to the reasoning stream — a run that hit `max_tokens` inside its thinking with the word "Estonia" in the last reasoning line passed too (reproduced from a local MiMo log).
- `hotel-lights` (`numeric_exact`) took the last number anywhere in the selected text: `Not 48` passed, `48 rooms out of 100` failed as "got 100", reasoning-only output could be scored, and a truncated stream was never labelled as such.

Changes:

- **Reasoning is never scored.** Only the visible `content` is used. Inline `<think>…</think>` blocks streamed inside `content` are split off (an unclosed `<think>` counts as reasoning). An empty visible answer is `truncated` / `stalled` / `timeout` / `fail (no visible answer)` depending on how the stream ended — never a pass.
- **Anchored answer extraction.** An explicit `Final answer:` / `Answer:` line wins over the last line; markdown emphasis, bullets and trailing punctuation are stripped. Incomplete streams (`finish_reason=length`, stall, wall-clock) are only scored when they carry an explicit anchored answer or a bare-number line.
- **New `country_exact` scorer for `estonia`, `estonia-v1`, `estonia-long`.** It extracts the country the answer *asserts*: negated mentions (`not Latvia`), parenthetical asides next to an asserted country, and superseded values (`from Latvia to Estonia`, `Latvia -> Estonia`) do not count. Results are labelled `PASS`, `DECOY` (committed to the planted country, Latvia), `NOT_STATED` (the model says the packet does not contain the answer), `AMBIG` (one conclusion line asserts two countries; scored wrong and flagged for review) or `FAIL` (other country / unparseable), with the parsed country in the report.
- **Strict `numeric_exact`.** Accepts a bare-number line, a number anchored at the end of the line (`= 48`, `answer is 48`, `Final answer: 48`) or a line whose only number is not negated or hedged; `Not 48`, `47, not 48`, hedged statements and multi-number lines without an anchor are `unparseable`, reported as such instead of as a wrong number.
- **Incomplete runs are reported, not hidden.** New labels `STALL` and `TIMEOUT` join `TRUNC` (glyph `⊘`). They still count as not-correct in the headline pass rate, but the selected-concurrency table adds `pass rate, finished runs only`, the score line lists every label with a count (`PASS 19 / FAIL 0 / DECOY 4 / NOT_STATED 5 / TRUNC 2`), and the Failed Final Answers table colours them apart. A client-side cancel (`q`) is `CANCEL` and not scored at all.
- **Estonia prompt v2.** The 700k-character packet is byte-identical; only the question tail changed: it now names the *vendor (manufacturer)* — the packet links a vendor account, never a "manufacturer" — and asks for exactly one `Final answer: <country>` line. The old tail is available as `--test-profile estonia-v1` (alias `estonia-legacy`), scored with the new scorer. `estonia-long` wraps the v2 prompt. Result metadata records `profile_version`, `scorer_version` and the sha256 of the prompt actually sent; `--compare-baseline` warns when prompt or scorer versions differ.
- **Sampling made visible.** New `--completion-stats-seed BASE` sends `seed = BASE + run_index` so the N resamples differ from each other but are identical across engines/quants. `--completion-stats-top-p` can now also come from a profile default. The Configuration panel prints the effective sampling (or "server/model defaults (unpinned)") and watchdog settings, and result metadata records temperature, top_p and seed. (0.4.31 also pinned `temperature 0.6` / `top_p 0.95` for the consistency profiles; that was reverted in 0.4.32.)
- **Watchdogs for uncapped runs.** `--completion-stats-stall-timeout` (default 600 s; 0 disables) closes a stream that produces no token for that long and scores it `STALL`. `--completion-stats-request-timeout` (default 0 = off) is a per-request wall-clock limit for models that loop without stalling when `max_tokens` is omitted; such runs are scored `TIMEOUT`. Previously the read timeout was unlimited and a looping model could hold the endpoint forever.
- Tests: `tests/test_answer_scoring.py` covers the fixtures above (real local final answers, the reported false positives, think-block splitting, watchdog labels, prompt v1/v2 integrity and the summary breakdown).

## 0.4.30 - unreleased

- `--forced-token-id`: fixed-token decode route diagnostic (logit_bias=100, temperature 0, ignore_eos) for the sustained/burst matrices.

## 0.4.29 - 2026-07-08

### Truncated vs unparseable scoring

- Dataset accuracy profiles (`gsm8k`, `mmlu-pro`, `gpqa-diamond`) now distinguish a **TRUNCATED** result — the model hit the `max_tokens` limit while still reasoning and never emitted an answer — from a genuine **unparseable (format)** miss where the model answered but the value could not be read. Both still count as wrong (accuracy is unchanged), but they are no longer conflated under the misleading "unparseable" label.
- The report shows a dedicated `truncated (no answer)` count, breaks `hit max_tokens` into "produced no answer" vs "answered before the cap", adds a `⊘` glyph and `TRUNC` label (quality bar, score line, and Failed Answers table), and explains the distinction in the interpretation note. A high truncated count is now an unambiguous signal to raise `--max-tokens`.
- The paired A/B comparison reports `truncated (no answer)` per side (a damaged quant that thinks longer truncates more, so this is itself a degradation signal) and renames the format-only count to `unparseable (format)`.
- Note: GSM8K truncations usually still surface as a wrong number rather than TRUNCATED, because truncated math reasoning almost always contains digits the scorer will read; the TRUNCATED category mainly benefits the multiple-choice profiles.

## 0.4.28 - 2026-07-08

### Dataset profile defaults

- Raised the default `max_tokens` of the dataset accuracy profiles (`gsm8k`, `mmlu-pro`, `gpqa-diamond`) from 65536 to 131072. Note that engines such as vLLM reject requests whose prompt plus `max_tokens` exceed the server `max_model_len`; on servers configured at or below 128k context, pass an explicit smaller `--max-tokens`.

## 0.4.27 - 2026-07-08

### Dataset profile defaults

- Raised the default `max_tokens` of the dataset accuracy profiles (`gsm8k`, `mmlu-pro`, `gpqa-diamond`) from 32768 to 65536, so heavy thinking-mode models never truncate on a healthy baseline and candidate `max_tokens` hits keep reading as degradation rather than budget artifacts. Override with `--max-tokens` as before; the value used is recorded in result metadata and checked implicitly by paired comparisons.

## 0.4.26 - 2026-07-06

### GPQA Diamond profile

- Added `--test-profile gpqa-diamond` (aliases `gpqa`, `gpqa_diamond`): all 198 graduate-level GPQA Diamond science questions (CC BY 4.0) as a frontier-difficulty accuracy anchor, scored by exact option-letter match with per-category (biology/chemistry/physics) accuracy and the same paired `--compare-baseline` support as gsm8k/mmlu-pro.
- Options are assigned to letters by a deterministic per-item shuffle seeded by the GPQA record id, so letter assignments and item ids are identical on every machine and across runs.
- Respecting the GPQA anti-contamination terms, the dataset is never stored in this repository: the official password-protected `dataset.zip` is downloaded from `idavidrein/gpqa` on first use, the archive and the derived canonical JSONL are both sha256-pinned, and the JSONL is cached under `~/.cache/llm_decode_bench/datasets/` only. A `.gitignore` entry guards against committing a local copy.
- Defaults match the other dataset profiles: temperature 0, `max_tokens` 32768, fixed concurrency 30, all 198 items (deterministic evenly-spread subset via `--profile-runs N`).

## 0.4.25 - 2026-07-06

### Dataset accuracy profiles and paired comparison

- Added `--test-profile gsm8k`: the full official GSM8K test split (1319 grade-school math problems, MIT license) as a multi-item accuracy benchmark. Every measured request is a different problem; scoring is exact final-number match with tolerant parsing (thousands separators, `$`/`%`, trailing punctuation).
- Added `--test-profile mmlu-pro`: a pinned deterministic stratified 1000-question subset of the TIGER-Lab/MMLU-Pro test split (Apache-2.0), shipped in `data/mmlu_pro_1000.jsonl` (largest-remainder allocation per category, floor-stride by `question_id`). Scoring is exact option-letter match with tolerant `Answer: <letter>` extraction; the report adds per-category accuracy.
- Datasets are sha256-pinned and resolved from `data/` next to the script, then `~/.cache/llm_decode_bench/datasets/`, then downloaded from the pinned source and verified; a hash mismatch is a hard error so runs on different machines always measure identical item sets.
- Dataset profiles default to temperature 0, `max_tokens` 32768 (common reasoning-model eval budget; a healthy baseline should essentially never truncate, so candidate `max_tokens` hits read as degradation, not artifacts), fixed concurrency 30, no prefix-cache scout, and all dataset items; `--profile-runs N` selects a deterministic evenly-spread N-item subset that stays identical across runs.
- Completion-stats machinery now supports per-item requests: run records carry `item_id`, `category`, expected/parsed answers, and the report gains an `accuracy` block (correct/scored, accuracy, Wilson 95% interval, unparseable count) plus `category_summaries`.
- Added `--compare-baseline`: after a dataset-profile run, results are paired per item id against a previous results JSON and the report/console gain accuracy deltas with Wilson intervals, correct/wrong flip counts and flip item ids, a two-sided exact McNemar p-value, per-category deltas, completion-token inflation, and `max_tokens`-hit counts.
- Added standalone `--compare-baseline a.json --compare-candidate b.json` comparison mode that runs without contacting any server.
- These profiles are intended as quantization-degradation anchors (e.g. GLM NVFP4 `w4a16` vs `w4a4`): run the same profile against each endpoint with identical engine flags and compare paired; the README documents the noise-floor protocol (same-endpoint self-comparison first).

### Completion-token profiles

- Added `--test-profile estonia-long`, which reuses the built-in Estonia prompt with a generic high-reasoning-effort system message and wrapper. It is intended to test whether models avoid premature short unknown/wrong answers without task-specific chain or decoy hints, uses `max_completion_tokens`, and sends MiMo `thinking.enabled` as a request override.

## 0.4.18 - 2026-05-15

### Decode warmup

- Standard decode runs now perform a hidden pre-measurement warmup at `C=1` using the largest requested context that fits the current model/KV limits.
- The warmup uses a separate prompt prefix so it does not populate the measured prefix-cache key or get recorded as a prefill result.
- `--decode-warmup-seconds` now defaults to `3`; set it to `0` to disable the hidden warmup.

## 0.4.17 - 2026-05-14

### Sustained decode timing

- Fixed duration-based Sustained Decode so the final matrix uses the same observed OpenAI stream-usage window as the live display.
- JSON now includes `measurement_wall_seconds` separately from `measurement_seconds`, making the requested wall window visible without diluting tok/s with the post-token cancel/scrape tail.

## 0.4.16 - 2026-05-14

### Sustained decode timing

- Fixed duration-based vLLM cells where the final aggregate tok/s could be lower than the last live value because the final Prometheus scrape time was accidentally included in the OpenAI stream-usage measurement window.
- The client-side measured window now closes exactly when `--duration` expires; server `/metrics` scraping remains a validation path and no longer extends the OpenAI throughput denominator.

## 0.4.15 - 2026-05-11

### AMD CPU fabric diagnostics

- Added bundled `tools/amd_fabric/llm_amd_fabric` helper source and Makefile for AMD dual-socket NUMA/fabric diagnostics.
- Added `--amd-fabric` and `--amd-fabric-only` to measure CPU-node vs memory-node read/write/copy bandwidth and pointer-chase latency.
- The AMD fabric report now includes NUMA distance, local/remote bandwidth summaries, bidirectional remote-read bandwidth on 2-socket systems, latency matrices, and xGMI reporting notes.
- AMD fabric default console output is now compact: one summary panel plus one combined `CPU node -> memory node` table. `--amd-fabric-detail` prints the separate full matrices.
- AMD fabric helper now auto-selects up to 64 CPUs per NUMA node instead of 32, and reports bidirectional remote read/write/memcpy saturation.
- The AMD fabric report now parses Linux `perf list --details data_fabric` for visible cross-socket `link_N` counter slots when available.
- Active xGMI socket-link count is explicitly marked as not exposed by standard Linux sysfs/procfs; measured off-diagonal NUMA bandwidth is used as the authoritative fabric signal.
- JSON output now embeds `amd_fabric` results and startup diagnostics when the diagnostic is run.

### P2P fabric diagnostics

- Restored the full default `P2P memcpy bandwidth GB/s` matrix while keeping the compact fabric cards and topology/allreduce/per-GPU summaries.
- Reworked the default P2P summary from a dense key/value table into compact human-readable cards.

## 0.4.14 - 2026-05-10

### Estonia profile live progress

- Completion-token profile mode now updates while requests are still streaming instead of only when a request finishes.
- The live view now shows scout status, queued/launched/active request counts, active stream elapsed time, estimated live tokens, estimated live tok/s, and latest answer text excerpts.
- The prefill scout row is now rendered as prefix-cache/prefill measurement with prompt tokens, TTFT, and prefill tok/s instead of a misleading one-token completed answer.
- Completion-token profile mode now includes the same live GPU/CPU hardware panel used by the normal decode dashboard when `nvidia-smi` is available.
- The hardware panel is placed in the top-right of the completion-token live layout instead of between result tables.
- `--test-profile estonia` now defaults to fixed `--profile-concurrency 30` and `--profile-runs 30` unless the user explicitly provides concurrency/runs/adaptive-level options.
- Recent runs now include the final answer or output excerpt, not just `ok/no`.
- `q` now performs a soft stop in completion-token profile mode and returns a partial final report from completed requests.
- `--dcp-size` now also scales SGLang `max_total_num_tokens` when `/get_server_info` reports only the local KV cache budget.

### P2P fabric diagnostics

- Added bundled CUDA/NCCL fabric diagnostic source and binary target under `tools/p2pmark`.
- Added `--p2pmark` and `--p2pmark-only` to measure CUDA peer memcpy and NCCL allreduce before inference and store the parsed result in JSON.
- P2P diagnostic console output now includes peer-access matrix, P2P bandwidth matrix, per-GPU in/out summaries, peer-distance topology probe, single-writer fan-out, ring bandwidth, all-to-all fabric stress, remote-read latency, and all allreduce rows instead of only a compact one-line summary.
- P2P diagnostic default output is now compact: fabric summary, peer-distance topology, allreduce table, and per-GPU compact view. `--p2pmark-detail` restores the expanded matrices and per-pair tables.
- P2P diagnostic default allreduce sweep compares custom PCIe allreduce vs NCCL from 256 B to 1 MiB, with winner and ratio per size; larger MiB sweeps can be requested explicitly.
- Startup now prints whether the NVIDIA P2P override is effectively loaded from `/proc/driver/nvidia/params`, and prints the suggested modprobe line when it is missing.
- `llm_decode_bench.py` now embeds a compressed Linux x86_64 CUDA/NCCL `llm_p2pmark` fallback helper, so raw single-file installs can run `--p2pmark-only` when compatible CUDA/NCCL runtime libraries are present.

## 0.4.13 - 2026-05-09

### Repository transfer

- Updated the auto-update source URL to the canonical `local-inference-lab/llm-inference-bench` repository after the GitHub transfer.

## 0.4.12 - 2026-05-06

### Prefill-only profiling

- Added `--prefill-only`, which implies `--standalone-prefill`, runs the cold-prefill profile, and exits before sustained decode or Burst / E2E.
- Standalone prefill rows now capture hardware summaries, including PCIe RX/TX averages, and store them in JSON.
- Final prefill tables now show PCIe RX/TX averages when hardware sampling is enabled.
- Hardware sampling now remains enabled in `--display-mode plain`; use `--no-hw-monitor` to disable it explicitly.

## 0.4.11 - 2026-05-04

### Built-in task profiles

- Added `--test-profile estonia`, a built-in GLM long-context completion-token profile with the prompt embedded directly in `llm_decode_bench.py` as a compressed `zlib+base64` blob.
- Added fixed profile controls: `--profile-concurrency` / `--completion-stats-concurrency` and `--profile-runs` / `--completion-stats-runs`.
- Selecting a test profile now implies completion-token statistics mode; if `--completion-stats` is used without `--prompt`, `--prompt-file`, or `--test-profile`, it defaults to `estonia`.
- Improved the live completion-token display with profile name, progress bar, active request count, running completion-token percentiles, correctness rate, TTFT, and generation throughput while the test is still running.
- Updated the completion-token final report to show profile metadata, requested runs, fixed/adaptive concurrency, prompt source, prompt size, and scoring configuration.

## 0.4.10 - 2026-05-01

### Completion-token statistics

- Added `--completion-stats`, a separate adaptive task benchmark for long-answer token-efficiency tests such as the GLM-5.1 dense MLA vs NSA comparison.
- The mode sends one optional prefix-cache scout request, probes increasing decode concurrency, selects the fastest aggregate generation-throughput level, and then collects at least `--completion-stats-min-results` completed answers at that selected concurrency.
- Added final report tables for per-concurrency probe results and selected-concurrency completion-token statistics: avg/p50/p90/p99 completion tokens, elapsed time, TTFT, generation tok/s, max-token hits, and correctness rate.
- Added `--prompt`, `--prompt-file`, `--completion-stats-concurrency-levels`, `--completion-stats-min-results`, `--completion-stats-correct-regex`, `--completion-stats-score-source`, `--completion-stats-save-text`, and related adaptive search controls.
- Completion-stats mode defaults to the GLM `testLuke5.txt` prompt when available locally and uses `40000` max tokens unless `--max-tokens` is explicitly provided.

## 0.4.9 - 2026-04-28

### Internal sync

- Synchronized the standalone `/mnt/llm_decode_bench.py` runtime version with the repository copy before adding the completion-token statistics mode.

## 0.4.8 - 2026-04-27

### Hardware monitor

- Added optional CPU temperature monitoring to the live hardware panel.
- Supports multi-socket/package style labels when exposed by `psutil.sensors_temperatures()` or `/sys/class/hwmon`.
- Hardware summary now includes max CPU temperature when available.

## 0.4.7 - 2026-04-27

### Final report

- The final Primary Summary now renders `Prefill tok/s` and `Aggregate decode tok/s` side-by-side on wide terminals, making the last screen easier to screenshot/share.
- Narrow terminals keep the previous stacked layout to avoid wrapping/cropping the matrices.

## 0.4.6 - 2026-04-27

### Prefill stability

- Added an explicit default-mode prefill/JIT warmup before measured integrated scout prefill rows.
- This makes the first reported 8k prefill row less dependent on whether the token-calibration probe ran cold or was loaded from the calibration cache.
- The warmup uses a unique `[WARMUP_*]` prefix, so it warms kernels/graphs without intentionally reusing the measured `[BENCH_*]` prefix-cache entry.

## 0.4.5 - 2026-04-27

### Startup visibility

- Startup diagnostics are now replayed into the live event log after the TUI starts, so engine detection, KV/cache info, prefill setup, token calibration, and related warnings remain visible.
- If `nvidia-smi` is not available, the benchmark prints a startup warning, records it in the event log, and disables the hardware panel instead of showing an empty/stale HW widget.

## 0.4.4 - 2026-04-27

### Live prefill progress

- Fixed integrated decode-scout prefill freezing the dashboard while waiting for the first token on long-context prompts.
- The TUI now refreshes during integrated prefill, scout-only prefill, and standalone cold-prefill requests, so hardware stats, elapsed time, and ETA keep moving while prefill is in flight.

## 0.4.3 - 2026-04-27

### Reverse proxies

- Fixed OpenAI-compatible reverse proxies that forward `/v1/*` but return 502 or non-Prometheus bodies for `/version`, `/get_server_info`, and `/metrics`.
- Such endpoints are now detected as `openai_proxy`, Prometheus diagnostics are disabled, and sustained decode warmup uses client stream activity instead of waiting 60 seconds for nonexistent scheduler metrics.

### Live prefill progress

- Added live prefill ETA/progress text for long-prefill models.
- The ETA uses the nearest completed prefill sample, including the observed tokenizer-token ratio, so long contexts show an approximate remaining time instead of only a static "prefill" status.
- When no prefill baseline exists yet, the dashboard explicitly says it is waiting for the first completed prefill sample.

## 0.4.2 - 2026-04-26

### Graceful Quit

- Fixed early `q` / Ctrl-C final reports losing already measured prefill rows.
- Partial prefill results are now snapshotted whenever an integrated scout, scout-only prefill, or standalone prefill row completes.
- Primary Summary now includes `Prefill tok/s` on interrupted runs as soon as any prefill row has been measured.

## 0.4.1 - 2026-04-26

### Metrics optionality

- SGLang without `--enable-metrics` is no longer fatal.
- Missing `/metrics` now produces a visible warning and the benchmark continues using OpenAI stream metrics for headline throughput.
- Scheduler/effective-concurrency, KV auto-detection from Prometheus, and Prometheus validation are marked unavailable when metrics are disabled.
- Duration warmup falls back to client stream activity when scheduler metrics are unavailable, avoiding the old 60 second wait for `running_reqs`.
- Request-count Burst / E2E mode also skips repeated `/metrics` scrapes when metrics are unavailable.

### Live dashboard

- Improved the mid-width hardware panel: it now gets more horizontal space and uses a real GPU table before falling back to the ultra-compact layout.

## 0.4.0 - 2026-04-26

### Measurement methodology

- Added three clearly separated benchmark layers: integrated prefill, sustained decode, and optional Burst / E2E decode.
- Kept duration-based Sustained Decode as the default tuning/regression signal. The benchmark waits for the server to admit the requested concurrency and pass warmup before measuring.
- Added request-count Burst / E2E-only mode with `--request-count` and `--warmup-request-count`, matching the finite request-burst style used by tools such as AIPerf.
- Added optional post-sustained Burst / E2E matrix via `--run-burst`, `--burst-request-count`, `--burst-warmup-request-count`, and `--burst-requests-per-concurrency`.
- Switched aggregate decode throughput to OpenAI stream usage where available, using continuous `completion_tokens` during the measured window. Prometheus generation counters remain as validation and scheduler telemetry.
- Changed request-count Burst / E2E payloads to request final OpenAI usage only. `continuous_usage_stats` is reserved for duration-based Sustained Decode, where it is required to measure inside an open time window.
- Reworked client latency metrics to follow OpenAI streaming semantics: TTFT starts at request submission, request latency ends at the last content token, and ITL uses the interval between first and last received content tokens.
- Sustained decode now computes observed ITL and per-user decode throughput from partial streams stopped at the measurement boundary, without using cancel or HTTP close time as a synthetic last token.
- Full request latency remains completed-stream-only.

### Prefill

- Integrated default prefill measurement into decode scout requests, avoiding the old extra repeated prefill phase for normal runs.
- Added scout-only extra prefill contexts through `--prefill-contexts`; default prefill contexts include `8k,64k,128k` plus non-zero decode contexts.
- Added `--standalone-prefill` for the previous cold-prefill profile when debugging ingest behavior.
- Added `--prefill-metric` with client headline measurement and optional Prometheus validation.
- Fixed the old misleading baseline-subtraction prefill approach; headline prefill is now client `prompt_tokens / TTFT`.

### Live dashboard

- Reworked the Rich TUI into adaptive wide, medium, and narrow layouts.
- Added a live hardware panel with GPU SM utilization, memory-controller utilization, VRAM usage, power, temperature, clocks, PCIe rx/tx, and CPU utilization/frequency.
- Added an event log for warmup, readiness, skips, and cell completion.
- Made the aggregate decode panel compact instead of stretching across unused screen width.
- Added inline aggregate-cell latency details when horizontal space allows: `tok/s + TTFT/ITL`. Narrower layouts fall back to stacked or compact cells.
- Added a decode speed trace with fixed deviation scaling so small variance does not look like large jitter.
- Improved terminal ergonomics: `q` now behaves like Ctrl-C and prints partial results instead of hard-exiting.
- Improved narrow-terminal rendering so hardware and decode panels avoid Rich ellipsis in important numeric columns.

### Final report

- Reordered final output so primary prefill and aggregate decode summaries are repeated at the end.
- Replaced the misleading global mixed client distribution table with per-cell client matrices.
- Added per-cell request latency matrices while keeping sample counts and full request-level distributions in JSON.
- The aggregate decode matrix can include compact per-cell `TTFT/ITL` detail; per-request throughput and request latency are shown separately.
- Added explicit notes when Burst / E2E was not run.

### Scheduler, KV, and diagnostics

- Added effective-concurrency tracking from scheduler metrics where available.
- Marked cells that cannot fit the configured KV budget and kept exact deficit information in JSON.
- Added `--dcp-size` support for deriving DCP-adjusted KV budget when server-side introspection is not available.
- Added startup diagnostics to JSON: benchmark args, relevant `NCCL_`/`VLLM_`/`SGLANG_`/`CUDA_`/`OMP_` environment variables, `uname`, GPU query output, and `nvidia-smi topo -m`.
- Added hardware summaries per measured cell when hardware sampling is enabled.

### JSON and documentation

- Expanded JSON output with decode mode, primary decode layer, burst settings, prefill mode, startup diagnostics, event log, hardware summaries, request samples, and methodology metadata.
- Updated README with the new benchmark layers, options, methodology, client latency semantics, hardware panel, and JSON structure.
- Added this CHANGELOG for versioned methodology changes.

### Compatibility and validation

- Kept support for vLLM and SGLang auto-detection.
- Kept Prometheus optional: it is used for validation, scheduler/effective-concurrency state, and server-side diagnostics, while OpenAI streaming remains the primary portable data source.
- Added parity-oriented request-count mode so comparable workloads can be checked against AIPerf-style finite request-burst measurements.
