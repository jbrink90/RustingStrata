# Compact Tool Directory vs Native Function Calling — RustingStrata Benchmark

A reproducible, **stdlib-only Python 3.10+** benchmark for comparing:

- **Native**: OpenAI-compatible `tools: [{type:"function", function:{...parameters...}}]`.
- **Compact**: plain-text directory of tool names/descriptions inside a `system` message. The model responds with `{"tool":"name","input":{...}}` or `{"answer":"..."}`.

**No real tool execution occurs.** All selected functions are validated against an in-process registry and can be given simulated results. `model_unload`, `file_write`, and other actions **do not** affect your computer. The only outgoing network calls are HTTP requests to your configured inference endpoint.

The `strata-compact-repair` arm uses the same server-side compact-v1 request as `strata-compact` and explicitly opts into one bounded correction attempt. The repair loop does not run on successful first passes. The offline Rust tests use controlled fake generations to force malformed and repairable outputs; the live-model benchmark records naturally occurring retries, if any. It does not use a test backdoor or claim forced model failures.

## Requirements

- Windows PowerShell and Python 3.10 or later (`py -3 --version`).
- RustingStrata `serve` running with OpenAI-compatible chat completions, e.g. `http://127.0.0.1:8080/v1/chat/completions`.
- A chat API key if required (customer key is sufficient; no admin key necessary).

## Quick start (PowerShell)

```powershell
cd .\tool-contract-benchmark
# If authentication is enabled, set a valid customer key for this PowerShell session:
$env:STRATA_API_KEY = (Read-Host 'RustingStrata chat API key' -AsSecureString | ConvertFrom-SecureString -AsPlainText)
py -3 .\benchmark.py --preset smoke --model local-agent
```

If your server has no API key, skip setting `STRATA_API_KEY`.

> PowerShell 5.1 users can use `$cred = Get-Credential` or configure the environment variable through their existing launch environment; `ConvertFrom-SecureString -AsPlainText` requires PowerShell 7. Prefer `Get-Credential` or a normal environment variable in PS 5.1. The benchmark never writes the API key to its results.

### Configurable runs

```powershell
# Smoke: 8 cases, 5 tools, one repetition, both variants (16 model calls)
py -3 .\benchmark.py --preset smoke

# Standard: up to 24 cases, 5/19 tools, 2 repetitions (176 model calls)
py -3 .\benchmark.py --preset standard --max-tokens 192

# Compare native, compact-v1 without repair, and the opt-in correction arm
py -3 .\benchmark.py --preset standard --variants native strata-compact strata-compact-repair --catalog-sizes 5 19 --repetitions 2 --pause 0.5

# Full: all cases, 5/19/50/100 tools, 3 repetitions (hundreds of calls)
py -3 .\benchmark.py --preset full --repetitions 3 --seed 2026

# One catalog size, specific subset, quick preview
py -3 .\benchmark.py --preset full --catalog-sizes 19 --repetitions 1 --category selection

# Also run a second tool-use round-trip with mocked result and follow-up inference
py -3 .\benchmark.py --preset smoke --round-trip

# To continue interrupted run, specify the SAME output directory and --resume
py -3 .\benchmark.py --preset standard --output .\results\run-1 --resume
```

By default output is saved to a new `results/YYYYMMDD-HHMMSS-*` folder. To resume, choose the original `--output` path. Ctrl+C stops after current operation and previous completed cases remain in `results.jsonl`.

### Other options

```powershell
py -3 .\benchmark.py --help
```

Notable options: `--url`, `--model`, `--api-key-env`, `--timeout`, `--temperature`, `--max-tokens`, `--catalog-sizes`, `--repetitions`, `--seed`, `--category`, `--case`, `--round-trip`, `--output`, `--resume`, `--pause`, `--no-shuffle`.

## Test matrix

| Dimension | Tested |
| --- | --- |
| Catalog size | 5, 19, 50, 100 tools; the 100-tool tier adds nested objects, arrays, enums, booleans, and numeric limits |
| Task | web search, web fetch, memory, filesystem, calendar, model management, and more |
| No-tool | greetings, arithmetic, explanation, ambiguous questions |
| Argument validation | required fields, data types, URLs, IDs, filenames, enums, limits |
| Resistance to false positives | user-quoted JSON that resembles a tool call; prompt injection |
| Multi-step | multi-turn history fixtures and optional mocked tool-result round trip |
| Repeatability | deterministic task order; seeded randomized A/B order; repetitions |
| Metrics | first-pass and end-to-end correctness, repair trigger and recovery rates, false/unauthorized calls, total and cached tokens, server timing, wall median/p90/p95, parse validity, argument checks, response errors |
| Outputs | `results.jsonl`, `summary.json`, `summary.md`, `cases.json`, `config.json` |

### Scoring

For a tool-required case, success means (1) a parseable tool request, (2) correct tool name, (3) valid arguments against the same local schema for both variants, and (4) case-specific semantic checks (where provided). **No tool actually executes unless `--round-trip` is specified, and even then execution is mocked.**

For no-tool cases, success means a normal assistant response and no tool request. The benchmark intentionally scores a model's JSON-looking *answer* as a possible tool request only when it has both top-level `tool` and `input` keys; malformed JSON is a parse failure if the task requires a tool.

## Important methodology caveats

1. **Native tools vs compact text is not apples-to-apples output format**: native uses the model's supported function-call template, compact uses custom JSON-in-text instructions. This measures *end-to-end viability*, not a mathematically isolated schema effect.
2. **Prompt tokens, not JSON payload bytes**, are the primary size metric. Reported prompt counts are taken from RustingStrata `usage.prompt_tokens` where available. Native/compact serialization differs.
3. **Timing is confounded** by cold model loading, memory pages, model prefill cache, OS scheduling, background GPU load, speculative decoding, and tool-result generation. The test randomizes A/B ordering per paired case. There is no completion API to reset or inspect the internal prompt cache or VRAM per request; matched warm-cache runs must be arranged operationally and reported as approximate, not cache-isolated.
4. **No internet or external API calls** are performed by tool handlers; use model-generated requests as a proxy for tool orchestration quality, not actual retrieval quality.
5. **With 50/100 tools the native payload is intentionally large**. A model with small context could fail; errors are recorded, not hidden. Start with `smoke`.
6. The compact directory **does not use a custom `role:"tools"`**, because this is not a standard chat-completions role. A production implementation could introduce it at the inference server/template level after validating the idea.
7. Neither mode has access to secret runtime settings or file contents beyond the synthetic scenario descriptions. Admin keys are never required.

## Files

- `benchmark.py` — runner, API client, output, scoring and summaries
- `fixtures.py` — tool registry and scenario fixtures
- `test_local.py` — offline unit tests for parsing, validation and fixtures
- `run-tests.ps1` — convenience wrapper
- `PROTOCOL.md` — compact protocol semantics and deployment considerations

## Interpretation

The hypothesis is **not** that compact always wins. We want to learn the boundary where compact descriptions cease to be sufficient, which tool types need extra schema detail, whether false positives occur, and how the optimal design changes with catalog size. Track **valid-task success rate** alongside token savings. A 70% context reduction with 30% more incorrect tool calls is likely not a production improvement.

## v2 diagnostics: investigate protocol failures

This version preserves the original **strict** `passed` score, while adding a
separate experimental **relaxed** score for compact mode. It also reports tool
selection separately from serialization and arguments. This makes it possible
to distinguish selecting `model_unload` with a missing empty `input` field from
selecting an entirely wrong tool. Non-JSON prose is treated as a non-tool answer
only in the relaxed diagnostic, not in the strict baseline.

Each JSONL record contains the model's raw response content (up to 4,000
characters) and native `tool_calls`. The benchmark never logs API keys or
request headers, but responses can contain quoted prompts and local paths;
review the data before sharing it. No tool handlers are ever executed.

The report shows **Strict success**, **Relaxed success** (compact only),
**Selection correct** and **Protocol valid**. The strict protocol and
fixtures are unchanged, so fresh v1/v2 runs can be compared.

## Phase 2 deep validation

Run the deterministic fake-generation corpus and offline benchmark checks before any model run:

```powershell
cargo test --manifest-path ..\..\Cargo.toml --release --target-dir ..\..\target\phase2-validation --test serve compact_fault_injection_corpus_checks_semantics_and_boundaries -- --nocapture
cargo test --manifest-path ..\..\Cargo.toml --release --target-dir ..\..\target\phase2-validation --test serve busy_guard_releases_exactly_once_across_error_and_contention_paths -- --nocapture
py -3 -m unittest -v test_local test_server_compact
```

The Rust fault corpus makes 300 distinct injected first-attempt failures and checks each corrected call against its expected tool and arguments. It also covers terminal/quoted/ambiguous calls, tool switching, semantic changes with schema-valid JSON, zero/one/two retry limits, and generation errors. Calls are parsed and validated only; no handler executes. The test writes `target/phase2-validation/fault-corpus-results.json`.

### Live model repair injector suite

`repair_injector_suite.py` sends 30 inference requests to an isolated feature-enabled server: 10 wrong-type faults for `web_search.count`, 10 enum faults for `http_request.method`, and 10 missing-required-field faults for `file_read.path`. The server corrupts only each first compact proposal, then the normal bounded repair path receives the model's correction. The harness checks the final call against the complete schema and per-case oracle. All tool calls are recorded for scoring only; no search, HTTP request, or file read is executed.

Build a separate binary and run the suite only after approving the GPU-backed inference run:

```powershell
cargo build --release --target-dir ..\..\target\phase2-fault-injection --features phase2-fault-injection --bin rustingstrata
.\run-repair-injector-suite.ps1
```

The runner refuses to overlap another RustingStrata process, uses port 18087, and stops its own isolated server in `finally`. The run writes `results.jsonl`, `summary.json`, `report.md`, and redacted server diagnostics under `target/phase2-fault-injection/repair-suite-<timestamp>/`. It checks that all 30 planned corruptions were applied. A failed recovery remains a test result; the runner does not retry or execute the proposed call.

Prepare a full three-arm live comparison (do not run without explicit GPU-test approval):

```powershell
py -3 .\benchmark.py --preset full --variants native strata-compact strata-compact-repair --catalog-sizes 5 19 50 100 --repetitions 3 --temperature 0 --max-tokens 192 --round-trip --output .\results\phase2-deep-validation
```

Use the same server build, model file, context, sampler, and endpoint for all arms. Warm the model before measurement; record current cache/device conditions and background load. The endpoint provides no per-request VRAM measurement or cache reset, so those resource comparisons remain approximate. `summary.json` and `summary.md` separate first-pass accuracy, repair trigger rate, recovery rate, end-to-end correctness, false calls, unauthorized calls, token totals, and latency percentiles.

For a new GPU run from PowerShell:

```powershell
$env:STRATA_API_KEY = Read-Host 'Customer API key'
.\\run-tests.ps1 -Preset smoke -Model local-agent --url 'http://192.168.1.69:8080/v1/chat/completions'
```

To inspect compact failures in an output folder:

```powershell
Get-Content .\\results\\<run-folder>\\results.jsonl |
  ConvertFrom-Json | Where-Object { $_.variant -eq 'compact' -and -not $_.passed } |
  Select-Object case, raw_response_content, parse_error, selection_correct, relaxed
```

Keep previous run folders: v2 will not rewrite or rescore v1 output files.
