# Phase 2 Deep Validation

## Scope and current result

This validation covers the opt-in same-model compact correction loop. Every deterministic tool call is parsed and checked against a local schema and case oracle; no tool handler is invoked. No inference server, GPU benchmark, deployment, merge, or push is part of this work.

The new deterministic corpus contains 300 unique recoverable fault cases (100 type mismatches, 100 enum mismatches, and 100 missing explicit paths), plus terminal, quoted-command, ambiguous-input, extra-field, tool-switch, semantic-mismatch, retry-limit, and injected-generation-error cases. Passing repairs must preserve the initially selected tool, satisfy the complete schema validator, and change only fields whose replacement is uniquely supported by the original user text. A structurally valid replacement that changes an unrelated field is rejected.

The local fake backend demonstrates state-machine and validator behavior. It does not estimate how often a real model will repair its own output; the suggested 95% held-out recovery target still requires a diverse, separately approved live-model experiment.

## Coverage matrix

| Area | Existing coverage | Added coverage | Remaining gap |
| --- | --- | --- | --- |
| Opt-in and Phase 1 compatibility | Repair extension validation; native and no-repair parser tests | Benchmark keeps native, compact Phase 1, and repair arms separate | No live matched-model regression run in this task |
| Envelope and full schema checks | Existing compact protocol tests cover required/type/enum/range/additional fields and allowed-tool membership | 300 repaired outputs are checked through the complete schema validator and a semantic oracle | Schema keyword support remains deliberately bounded |
| Repairable faults | Existing controlled wrong-type, range, enum, and explicit missing-value examples | 100 cases per fault class with unique prompts/values | Real-model held-out repair rate not measured here |
| Terminal and adversarial cases | Existing unknown-tool, quoted-command, ambiguous-string, and extra-field tests | Fake-generator asserts no retry on unknown tools, quoted commands, ambiguous arrays/strings, and extra fields | Quote detector remains a bounded phrase heuristic |
| Semantic preservation | Previously schema/tool only; corrected valid values could differ from request | Valid-schema wrong-query correction is rejected; changed fields must match a unique explicit value | General semantic entailment is not proven by schema checks; broader held-out adversarial review remains needed |
| Tool switching | Existing bounded repair test | Explicit injected switch attempt is rejected | No production endpoint or executor test by design |
| Retry limits | Existing tests cover zero, one, and hard-capped two retries | Corpus checks all three limits and aggregate token accounting for a three-attempt result | A second retry may still consume meaningful inference cost; live distribution unknown |
| Cancellation / disconnect / timeout | Existing request path checks client disconnect and deadline during generation | Fake backend failure and drop-based busy guard test error cleanup and overlapping owners | No socket-level cancellation, worker-queue race, or real deadline integration test could run under this environment's loopback socket restriction |
| Busy accounting | Prior request path manually decremented across branches | `BusyGuard` releases once on explicit release, drop, and error return | Full multithreaded worker scheduling/queue contention still needs an in-process worker harness |
| Tool breadth and conversations | Earlier benchmark uses 5/19/50 catalogs and mostly one-turn prompts | Harness supports 5/19/50/100 catalogs, varied nested/array/enum/boolean/numeric schemas, and multi-turn history fixtures | 100-tool long-context live behavior not measured |
| Resource economics | Existing benchmark records tokens, cache counts, timing, and wall latency | Summary adds first-pass/repair/recovery/end-to-end metrics and wall p90/p95 | Completion API exposes neither prompt-cache reset nor per-request VRAM; GPU/resource comparison remains approximate |
| Client compatibility | Existing successful responses preserve standard OpenAI `tool_calls` | Native, Phase 1, and Phase 2 remain distinct benchmark arms | No live response-shape comparison in this task |

## Reproduction

From `tools/tool-contract-benchmark` in PowerShell:

```powershell
cargo test --manifest-path ..\..\Cargo.toml --release --target-dir ..\..\target\phase2-validation --test serve compact_fault_injection_corpus_checks_semantics_and_boundaries -- --nocapture
cargo test --manifest-path ..\..\Cargo.toml --release --target-dir ..\..\target\phase2-validation --test serve busy_guard_releases_exactly_once_across_error_and_contention_paths -- --nocapture
py -3 -m unittest -v test_local test_server_compact
```

The Rust fault-corpus test writes machine-readable output to `target/phase2-validation/fault-corpus-results.json`; the passing run snapshot is checked in as [phase2-validation-results.json](phase2-validation-results.json). Benchmark runs write JSONL per-case rows and `summary.json`/`summary.md` into the selected output directory. The benchmark only sends inference HTTP requests; simulated round-trip results are labeled mock data.

The full live comparison command is documented in the benchmark README. It is intentionally not run here. Before a live run, hold the model/build/sampler/context constant across all three arms, warm the model, record background GPU load and cache conditions, and evaluate paired task correctness alongside token and latency results. There is no server interface for clearing or inspecting prompt cache in a controlled way, so it cannot claim strict matched-cache isolation.

## Results recorded for this validation

- Rust library and binary: `cargo check --lib --bin rustingstrata` passed.
- Python benchmark unit suites `test_local` and `test_server_compact`: 17 tests passed.
- Python syntax compilation passed.
- The Python localhost integration test is not runnable under this sandbox: Windows rejected loopback `bind`/connect with `WinError 10013`. This is an environment restriction; it was not bypassed.
- The first default debug Rust test attempt failed at Windows linking with unresolved LLVM symbols in pre-existing `ash` objects. Subsequent Rust execution uses the separate `target/phase2-validation` release artifact directory.
- The deterministic validation pass above did not run live inference. A later, separately approved full compiled benchmark is recorded below; it ran only on isolated ports and did not execute tools or alter a production server.

## Full compiled benchmark (2026-12-05)

The release executable at `target/phase2-validation/release/rustingstrata.exe` was run with Qwen3 4B Instruct 2507 Q5_K_M, context 4096, temperature 0, maximum 192 generated tokens, one inference slot, and a 4096 MiB VRAM margin. The three arms used the same compiled server/model: native, compact Phase 1, and compact Phase 2 with one retry enabled. The full matrix ran 48 cases at 5/19/50/100 tools with three repetitions: 1,314 primary requests. Returned tool calls and follow-up results were mocked; no tool handler executed.

| Catalog | Native strict | Phase 1 strict | Phase 2 strict | Native HTTP errors | Phase 1/2 HTTP errors each | Phase 2 retry triggers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 60/60 | 60/60 | 60/60 | 0 | 0 | 0 |
| 19 | 105/108 | 108/108 | 108/108 | 0 | 0 | 0 |
| 50 | 126/126 | 120/126 | 120/126 | 0 | 6 | 0 |
| 100 | 0/144 | 135/144 | 135/144 | 144 | 9 | 0 |
| **Total** | **291/438 (66.4%)** | **423/438 (96.6%)** | **423/438 (96.6%)** | **144** | **15** | **0** |

There were zero unauthorized tool selections. Native produced three wrong-tool selections in the 19-tool catalog (`gpu_status` for an unload request). Compact produced no false tool selections; its failures were HTTP 502 protocol/schema rejections: six at 50 tools and nine at 100 tools in each compact arm. Native's 144 failures at 100 tools were HTTP 400 prompt-length errors (about 8,440 tokens against the 4,096-token context). Thus Phase 2 had the same first-pass and end-to-end accuracy as Phase 1 in this run; with no repair triggers, recovery rate is unobserved, not demonstrated as zero-capability.

Median paired prompt-token savings versus native were **60.39%** for both compact arms. Average total tokens per successful/usage-reporting request for Phase 1 and Phase 2 were 378.9 (5 tools), 664.86 (19), 1,161.95 (50), and 2,347.98 (100). Failed HTTP responses without usage are excluded. Phase 2 median wall/p95 latency by catalog was 568/1,213 ms, 664/1,049 ms, 941/1,227 ms, and 383/1,719 ms respectively. Phase 1 medians were 627, 697, 917, and 570 ms. The request order was shuffled and prompt caching was shared, not reset or matched per arm; these latency figures are descriptive and do not isolate repair overhead. VRAM peaked near 6.8 GiB of 12 GiB, then returned to the observed 2.8 GiB idle baseline. The server and ports 18085/18086 were confirmed stopped/clear afterward.

The full run initially attempted 879 mocked follow-ups; 660 compact Phase 1/2 follow-ups were rejected with HTTP 400 because the benchmark incorrectly set `tool_choice: none`, which turns compact tool calling off. The harness was fixed to keep tool calling enabled in compact follow-ups and regression tested. A compiled 12-request smoke across all four catalog sizes then made 11 eligible follow-ups: all 11 returned a response and none had HTTP errors; only one answer explicitly acknowledged the simulation. This separate smoke does not change the 1,314 primary-request scores.

Artifacts (under the ignored validation target directory): `target/phase2-validation/full-compiled-20261205-121024/results/summary.md`, `summary.json`, and `results.jsonl`; the corrected follow-up smoke is under `target/phase2-validation/roundtrip-check-20261205-123951/results/`.

## Unresolved risks and next experiments

1. Run the deterministic Rust fault corpus and busy-permit regression in a clean release target; inspect the generated JSON before relying on the stated case counts.
2. Add an in-process worker/queue test seam to exercise real request cancellation, disconnect, deadline expiration, and dispatch contention without public HTTP backdoors.
3. Extend semantic review with a held-out corpus that scores expected tool and every relevant argument independently of the model output. Keep quoted/injected/unknown/unauthorized cases terminal.
4. After explicit approval, run a small warm-up and paired smoke at the same model configuration. Only after it passes should the several-hundred-case 5/19/50/100 live run be considered.
5. Capture device-memory and responsiveness measurements through an external observer if desired; the completion endpoint does not expose per-request GPU memory, and no second inference model should be introduced for this validation.

The deterministic corpus is an implementation regression suite, not a substitute for the requested real-model recovery-rate target. Do not treat synthetic success rates as release-level model accuracy.
