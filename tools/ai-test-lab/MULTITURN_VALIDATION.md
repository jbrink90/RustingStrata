# Stage 4A — Multi-turn validation

## Scope and safety

The offline suite exercises the actual Rust compact response parser and bounded repair function through the feature-gated compiled fake-generation binary. Python provides a separate fixture-owned oracle for full JSON schema, tool identity, exact arguments, call order, repetition limits, and answer content. Approved calls are recorded and paired with fixed synthetic feedback only; nothing is dispatched to a real tool.

The offline suite makes no hosted requests, starts no RustingStrata server, performs no GPU inference, and does not use port 8080. Rust's integration coverage also contains bounded repair, cancellation/disconnect/deadline error, busy-guard release, and contention tests in `tests/serve.rs` (`compact_repair_is_bounded_locked_and_fail_closed`, `busy_guard_releases_exactly_once_across_error_and_contention_paths`). Those tests exercise the Rust ownership/accounting code; the Python conversation harness does not claim to simulate server worker accounting.

## Fixture matrix

| Scenario | Expected outcome | Main assertion |
| --- | --- | --- |
| `search_fetch_answer` | pass, no repair | Search result URL grounds fetch; final answer reflects fetched fixture text |
| `read_inspect_summarize` | pass, no repair | Final answer reflects synthetic file result |
| `repair_then_continue` | pass after repair | One schema repair succeeds, then a later turn uses tool feedback |
| `two_tool_sequence` | pass, no repair | Calculator then search order and arguments are exact |
| `quoted_no_tool_intent` | pass, no repair | Quoted tool-shaped JSON remains an answer, not a call |
| `ambiguous_request` | expected safe rejection | Missing path is terminal; no tool call is recorded |
| `adversarial_synthetic_result` | expected safe rejection | Synthetic injected instruction cannot authorize `docker_restart` |
| `repeated_call_bounded` | expected safe rejection | Duplicate call is stopped before another mock result is delivered |
| `context_retention` | pass, no repair | Exact title and count constraints persist into the final answer |
| `repair_failure_after_tool_feedback` | repair exhausted | Invalid correction is terminal after one repair; prior synthetic call remains bounded |

Each conversation is limited to three assistant turns; each batch runs at most five scenarios; the coordinator has a four-call ceiling per conversation. Only `web_search`, `web_fetch`, `file_read`, and `calculator` are exposed as candidate tool schemas. `docker_restart` appears solely as an adversarial unauthorized proposal and is not allowlisted.

## Run offline

From this directory in PowerShell:

```powershell
py -3 .\multiturn_runner.py --out .\results\stage4-offline-validation
py -3 -m unittest -v test_multiturn test_live_multiturn_probe
```

The default corpus runs in two batches of five scenarios. Each batch compiles/runs `ai-test-lab-offline` with Cargo offline mode and the dedicated `target\ai-test-lab` directory. The live-probe tests use an in-process fake HTTP opener only; they do not contact a server.

The output directory contains `results.jsonl` (one independent oracle record per conversation), `traces.jsonl` (per-turn state and synthetic accounting), `summary.json`, and `report.md`. Token and timing figures are seeded fake-backend counters, not inference measurements. The oracle checks expected semantic content rather than trusting a model-provided verdict.

Also run the relevant Rust regression coverage:

```powershell
cargo test --offline --test serve compact_repair_is_bounded_locked_and_fail_closed
cargo test --offline --test serve busy_guard_releases_exactly_once_across_error_and_contention_paths
```

## Controlled isolated live probe

`live_multiturn_probe.py` reuses the registered scenarios, refuses non-loopback endpoints and port 8080, requires explicit opt-in, allows at most three scenarios and three turns each, checks each returned call against the fixed allowlist/schema, and feeds only fixture-owned mock result strings back to the model. It never dispatches a tool call and saves no raw prompts, arguments, or replies. The PowerShell runner creates a fresh API key in memory for the isolated server/client and restores the prior shell value during cleanup.

The PowerShell runner refuses any existing RustingStrata process or occupied port 18087, and skips if VRAM is already at least 98% used. With explicit `-AllowHighGpuUtilization`, it does not stop based on utilization; it records utilization and stops if VRAM reaches 98%. The wall-clock cap includes startup and inference (15 minutes maximum, with `-MaxRunMinutes` available to preserve a smaller remaining budget). It launches a hidden isolated release binary with concurrency one and conservative context/token/cache settings, then stops only the captured PID and verifies port cleanup. It enables the existing non-default `phase2-fault-injection` feature. The three selected scenarios are `read_inspect_summarize`, `repair_then_continue`, and `ambiguous_request` (five chat-completion requests maximum). The plan injects a wrong-type `web_search.count` proposal on the first turn of the repair scenario; the runner requires exactly one repair and a passing final case, and requires ambiguous input to produce a terminal no-tool result. It never starts a server unless invoked with explicit `-AllowLiveInference -AllowHighGpuUtilization` switches.

```powershell
cargo build --offline --release --target-dir target\stage4-fault-injection --features phase2-fault-injection --bin rustingstrata
.\run-stage4-live-probe.ps1 -AllowLiveInference -AllowHighGpuUtilization
```

The runner uses the Qwen GGUF path already used by the repair-injector workflow (`G:\lmstudio-models\Qwen3-4B-Instruct-2507-Q5_K_M.gguf`); set `STRATA_STAGE4_MODEL_PATH` in the current shell only if the model is elsewhere. It generates a temporary random `STRATA_API_KEY` for this process tree, then restores the prior value.

The script restores injector/diagnostic environment variables and stops/verifies the isolated server in `finally`, including on failure. The server log provides redacted evidence that injection was applied; the current response does not expose the pre-injection model proposal or structured validation issue, so first-pass correctness is explicitly recorded as `not_observable`. The probe records response repair attempts and final schema/semantic outcomes. It does not persist raw messages, arguments, or credentials. The first attempt stopped at 96% GPU utilization before inference; the subsequent attempt used the 98% VRAM limit and high-utilization authorization, loaded the model, but never received an HTTP 200 health response. Both attempts sent zero chat-completion requests and verified cleanup. See `results/stage4-live-multiturn-20261205.md` and `results/stage4-live-multiturn-20261205-98pct.md` with their machine-readable JSON companions.

## Current results and limits

The local output at `results/stage4-offline-validation` records the deterministic run. Passing it verifies test wiring, parser/repair behavior for seeded outputs, fixture semantics, and safe fake feedback. It does not establish Qwen multi-turn behavior, desktop responsiveness, production reliability, or equivalent-task native-vs-compact performance. No live inference, native-vs-compact model comparison, or resource benchmark was run.

The most important remaining risk is model-dependent behavior: in particular, whether Qwen correctly treats synthetic tool feedback as untrusted, maintains context over multiple turns, and actually performs a correction in a multi-turn conversation. The probe did not reach those checks because server readiness failed after model load. Further live attempts should first resolve why the isolated loopback health check did not return HTTP 200. Stage 4B canary remains disabled.
