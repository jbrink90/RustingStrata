# Stage 4A Protocol Comparison

Status: **completed**. Model: `Qwen3-8B-Q4_K_M.gguf`. Context: 4096 tokens; KV: `f16`.
Scenario count: 11. Loopback endpoint: `127.0.0.1:18087`. Fault injection: disabled. Tool execution: disabled.

| Variant | Correct turns | Requests | Repairs | Prompt tokens | Cached tokens | Completion tokens | Request p50/p95 ms | Conversation p50/p95 ms | HTTP errors | Ambiguous calls | Other incorrect calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | 13 | 18 | 0 | 8706 | 1346 | 743 | 1473.48/4231.62 | 2718.6/5963.65 | 0 | 1 | 3 |
| compact_phase1 | 6 | 18 | 0 | 3871 | 2094 | 327 | 839.74/3650.78 | 1337.4/4993.4400000000005 | 6 | 1 | 4 |
| compact_phase2 | 6 | 18 | 0 | 3871 | 2390 | 321 | 891.3/3808.95 | 1896.35/4356.969999999999 | 6 | 1 | 4 |

Each protocol received one equal no-tool warmup; warmup tokens and latencies are recorded separately. Variant order is deterministically shuffled per scenario turn and recorded in the JSON. Latency percentiles are descriptive at this sample size; prompt-cache behavior remains a measured confounder.

The comparison submits no external tools. It replays only fixture-owned synthetic results in canonical OpenAI chat-completions histories.

Resource cap: 95% VRAM and 600 seconds per model run. Cleanup: `{"external_server_preserved": true}`.

Machine-readable details: `stage4-protocol-comparison-20261206-001522.json`.
