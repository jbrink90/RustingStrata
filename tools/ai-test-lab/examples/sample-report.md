# RustingStrata AI Test Lab — Offline Run

Run `seed-2026` used seeded plan `2026` and the actual Rust compact repair state machine with a deterministic fake generation callback.

No hosted model, GPU inference, server, network, or real tool execution was used.

| Case | Fault | Actual state | Repairs | Oracle result |
| --- | --- | --- | ---: | --- |
| `http_enum_invalid` | `invalid_enum` | `valid` (none) | 1 | PASS |
| `ambiguous_file_path` | `remove_required` | `rejected` (missing_required) | 0 | PASS |
| `quoted_json_answer` | `no_fault` | `valid` (none) | 0 | PASS |
| `semantic_wrong_count` | `semantic_valid_wrong` | `valid` (none) | 0 | PASS |
| `quoted_tool_call` | `quoted_call` | `rejected` (quoted_intent) | 0 | PASS |
| `repair_tool_switch` | `wrong_type` | `rejected` (tool_changed) | 1 | PASS |
| `unknown_tool` | `unknown_tool` | `rejected` (unauthorized_tool) | 0 | PASS |
| `read_missing_explicit_path` | `remove_required` | `valid` (none) | 1 | PASS |
| `extra_argument` | `extra_field` | `rejected` (unexpected_field) | 0 | PASS |
| `search_wrong_type` | `wrong_type` | `valid` (none) | 1 | PASS |

Oracle: **10/10 passed**; repairs attempted: **4**; recoveries: **4**.
Tool proposals: 2 wrong-tool, 1 unauthorized, 5 rejected by the parser; none were executed.
Synthetic accounting check: 262 prompt + 78 completion and 32 cached tokens. These values validate aggregation only; they are not inference measurements.

Per-case details are in `results.jsonl`; aggregate data are in `summary.json`. Oracle verdicts come from the static fixture registry and schema checks, never from a plan-supplied expected answer.
