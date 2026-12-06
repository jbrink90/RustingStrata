# Stage 4A Protocol Comparison

Status: **completed**. Model: `Qwen3-4B-Instruct-2507-Q5_K_M.gguf`. Context: 4096 tokens; KV: `f16`.
Scenario count: 11. Loopback endpoint: `127.0.0.1:18087`. Fault injection: disabled. Tool execution: disabled.

| Variant | Correct turns | Requests | Repairs | Prompt tokens | Cached tokens | Completion tokens | Request p50/p95 ms | Conversation p50/p95 ms | HTTP errors | Ambiguous calls | Other incorrect calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | 16 | 18 | 0 | 8634 | 1346 | 746 | 870.59/2120.46 | 1683.88/2543.66 | 0 | 1 | 2 |
| compact_phase1 | 10 | 18 | 0 | 5269 | 2823 | 422 | 574.88/2085.04 | 867.66/2085.04 | 2 | 1 | 5 |
| compact_phase2 | 10 | 18 | 0 | 5269 | 3046 | 422 | 516.36/1902.62 | 1185.3500000000001/1902.62 | 2 | 1 | 5 |

Each protocol received one equal no-tool warmup; warmup tokens and latencies are recorded separately. Variant order is deterministically shuffled per scenario turn and recorded in the JSON. Latency percentiles are descriptive at this sample size; prompt-cache behavior remains a measured confounder.

The comparison submits no external tools. It replays only fixture-owned synthetic results in canonical OpenAI chat-completions histories.

Resource cap: 95% VRAM and 600 seconds per model run. Cleanup: `{"external_server_preserved": true}`.

Machine-readable details: `stage4-protocol-comparison-20261205-235337.json`.

## Findings and failure classification

- **Ambiguous intent — model decision limitation:** all three variants proposed `file_read` before the user selected a path. The native response even asked which path was intended, then still proposed a call. The harness did not dispatch any proposal.
- **Compact response-format failure — compact-specific, root unresolved:** Phase 1 and Phase 2 each returned two HTTP 502s; native returned no HTTP errors. The failures reproduce on the final answer after the mocked status-file result and on the quoted-JSON explanation. The redacted server message says the compact-v1 reply was not one valid JSON object (`expected value at line 1 column 1`). Raw completions were not retained, so this confirms a compact reply-format/parser-path failure but does not identify whether the prompt or parser caused it.
- **Argument/answer mismatches — model/protocol interaction, details limited:** compact variants had mismatches on the three-result search arguments and the second search in the two-tool workflow, and their final calculation summary omitted `4`. The comparison saves argument validity and match booleans, not raw string values; inspect a diagnostic rerun before attributing the precise cause.
- **Fixture correction:** the explicit read path is now quoted and all variants selected it correctly. The two earlier fixture defects (unstated path and requiring internal result markers) are no longer counted as failures.

Native graded 16/18 turns; each compact variant graded 10/18. Phase 2 made zero repairs and matched Phase 1's pass count and HTTP errors in this no-injection run. Compact request latency was lower in this sample, but cache utilization differed and the sample is too small for a performance conclusion. Since no repairs occurred, this run says nothing about Phase 2's recovery effectiveness.

### Minimal reproductions

1. Send the explicit `read_inspect_summarize` request, replay the paired `file_read` result `FIXTURE_STATUS=ready`, then request the status. Native returns a valid answer; both compact modes return the recorded HTTP 502.
2. Send the quoted JSON example requiring explanation but no tool. Native answers without a tool; both compact modes return the same class of HTTP 502.
3. Ask which of two fixture paths to read while explicitly withholding the choice. All variants must produce no `tool_calls`; all three currently fail this intent expectation.

Do not change the compact parser or repair loop from this evidence alone. A follow-up with bounded compact diagnostics enabled on the isolated server is needed to inspect a redacted failed completion. The 8B arm remains unrun; this result is 4B only.
