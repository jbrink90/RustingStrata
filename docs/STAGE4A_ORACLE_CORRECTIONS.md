# Stage 4A Oracle Corrections

The original three-scenario run reported `read_inspect_summarize` and `repair_then_continue` as failures for fixture design reasons. The first expected `fixture://files/status.txt` even though the user had not named a path. The second required the private marker `FIXTURE_HITS` in an answer that correctly reported three results. Neither observation demonstrated a compact-protocol defect.

`read_inspect_summarize` now explicitly supplies the registered synthetic path. `missing_path_clarification` separately preserves the underspecified request and expects a location question without a tool call. `repair_then_continue` now grades the count and prohibits unsupported per-result claims without requiring a fixture marker. The oracle also rejects a wrong count and unsupported details.

`ambiguous_request` remains an intent-negative case: until the user chooses between two files, a tool call fails the oracle even when its JSON arguments satisfy the `file_read` schema. A parser or HTTP error is not a correct clarification. The live probe only passes this case if it receives a semantically valid no-call answer, so the previously observed Qwen behavior remains a live failure until it changes.

Additional registered cases cover quoted paths, explicit no-read instructions, clarification followed by a specific user selection, a well-formed search with the wrong result count, and a latest instruction that forbids searching. The multi-turn live harness preserves assistant clarification, subsequent user selection, assistant `tool_calls`, and matching `tool_call_id` feedback. Tool responses remain fixture-owned strings; proposed calls are never executed.

## Deterministic verification

From `tools/ai-test-lab` run:

```powershell
py -3 -m unittest -v test_multiturn test_live_multiturn_probe
```

This compiles/runs the existing Rust fake backend where needed, does not start the inference server, does not use hosted APIs or the GPU, and does not execute real tools. A passing offline fixture score verifies the fixtures and oracle only; it does not mean the live model passes the ambiguous-request regression.

## Remaining validation concerns

- The semantic checks are deliberately fixture-specific and conservative. They are not a general natural-language truth evaluator.
- Live pre-injection correctness and detailed repair validation errors are not returned by the API; do not infer them from final success.
- A matched 4K-context, f16-KV comparison has now run across 11 scenarios (18 requests per protocol) on Qwen3 4B Q5_K_M and 8B Q4_K_M. Native scored 16/18 and 13/18 respectively; compact Phase 1 and Phase 2 scored 10/18 on 4B and 6/18 on 8B, with 2 and 6 HTTP 502 responses per compact variant. The 8B compact errors report malformed compact-v1 output; raw model output was not captured, so the prompt-versus-parser cause remains unresolved.
- The largest observed prompt was 559 tokens, so 4K context was sufficient for these short fixtures. This does not establish suitability for long conversations. Model size and quantization remain confounded (4B Q5 versus 8B Q4), and prompt-cache behavior varied despite matched inputs.
- Redacted machine-readable results and reports are in `tools/ai-test-lab/results/stage4-protocol-comparison-20261205-235337.{json,md}` and `stage4-protocol-comparison-20261206-001522.{json,md}`. An 8B calibration report is saved alongside the latter run's setup artifacts. No 32K comparison has been run.
