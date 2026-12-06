# RustingStrata AI Test Lab

An offline-first QA engineer for the compact tool protocol and bounded repair loop. The deterministic Rust fake-backend harness is the default. An optional hosted planner and analyst can propose only registered synthetic fixtures; all proposals pass local policy and all outcomes are graded by the independent local oracle.

## Safety boundaries

- Hosted access is opt-in on every hosted command with `--allow-hosted-api`. Without it, no credential is read and no provider request can be made.
- Credentials are read from the environment only. No `.env` loader, credential file, or secret persistence is added.
- Planner inputs contain fixture metadata and redacted aggregate metrics, never raw prompts, arguments, file contents, URLs, paths, or logs. The analyst receives only locally graded aggregate data.
- A generated plan may select registered fixture IDs and provide a short inert hypothesis. It cannot add tools, fixtures, prompts, schemas, expected outcomes, commands, URLs, paths, retries, repetitions, or resource budgets.
- Every proposal is checked locally against the fixture registry and strict plan policy before it is written as an accepted plan. The local oracle computes every verdict; hosted output cannot set or change one.
- Accepted plans run only through the offline Rust fake-generation binary. It does not load RustingStrata, start a server, access a GPU, make network requests, or dispatch tool calls.
- Hosted API access sends synthetic test metadata to the configured provider. It is separate from RustingStrata inference. There is no live-server or real-tool execution path.
- Provider errors and saved artifacts do not include response bodies or credentials. Request bodies and responses are size-limited, redirects are disabled, and HTTP is permitted only for loopback mocks.

## Offline commands

From this directory in PowerShell:

```powershell
py -3 .\lab.py list
py -3 .\lab.py plan --source fixtures --seed 2026 --max-cases 10 --out .\results\seed-2026-plan.json
py -3 .\lab.py execute --mode offline --plan .\results\seed-2026-plan.json --out .\results\seed-2026-run
py -3 .\lab.py report --input .\results\seed-2026-run
py -3 -m unittest -v test_lab test_adaptive
```

`execute` builds the separate `ai-test-lab-offline` binary behind the non-default `ai-test-lab` Cargo feature. Cargo runs with `--offline` and a dedicated target directory. Normal RustingStrata targets and production configuration are untouched.

## Hosted configuration

Set these only in the shell used for the hosted run:

```powershell
$env:OPENAI_API_KEY = "your-provider-key"
$env:AI_TEST_LAB_MODEL = "your-mini-model"
# Optional OpenAI-compatible endpoint; default is https://api.openai.com/v1
$env:AI_TEST_LAB_BASE_URL = "https://api.openai.com/v1"
```

Supported settings:

| Variable | Default | Bound |
| --- | --- | --- |
| `AI_TEST_LAB_BASE_URL` | `https://api.openai.com/v1` | HTTPS; HTTP loopback only for mock tests |
| `AI_TEST_LAB_MODEL` | required | configured mini-class model name |
| `AI_TEST_LAB_API_KEY_ENV` | `OPENAI_API_KEY` | name of the environment variable holding the credential |
| `AI_TEST_LAB_TIMEOUT_SECONDS` | `30` | 1–60 seconds |
| `AI_TEST_LAB_MAX_REQUESTS` | `4` | 1–4 requests in Stage 2 commands; Stage 3 permits up to its explicit `--max-requests` cap of 10 |
| `AI_TEST_LAB_MAX_TOTAL_TOKENS` | `12000` | 256–24000 reserved/observed tokens |
| `AI_TEST_LAB_MAX_OUTPUT_TOKENS` | `1024` | 1–2048 tokens per request |
| `AI_TEST_LAB_COMPLETION_TOKEN_FIELD` | `max_completion_tokens` | `max_completion_tokens` or `max_tokens` for compatible providers |

The client uses the Chat Completions `response_format: json_schema` strict mode and does not fall back to unstructured output. Configure a compatible endpoint and model that support strict structured outputs. Request/token budgets are enforced before each call; when a provider returns usage, it is recorded and reconciled with the conservative preflight reservation. A failed request consumes its reservation. No credentials are printed or saved.

## Hosted plan review (plan only)

One hosted request proposes a plan. It does not execute the plan:

```powershell
py -3 .\lab.py plan --source hosted --allow-hosted-api --seed 2026 --max-cases 5 --out .\results\hosted-plan.json
```

Optional prior results are locally reduced to fixture IDs and aggregate metrics before being sent:

```powershell
py -3 .\lab.py plan --source hosted --allow-hosted-api --context .\results\seed-2026-run --seed 2027 --max-cases 5 --out .\results\hosted-plan.json
```

The command writes a plan containing only accepted cases, plus `hosted-plan-review.json` and `.md` with per-proposal accepted/rejected policy codes. Rejected raw model content is not persisted. Run a reviewed plan separately with the offline `execute` command above.

## Hosted analysis

The analyst sees redacted, locally graded aggregates only. Its comments and fixture follow-ups are suggestions; local policy filters them, and it cannot alter oracle verdicts:

```powershell
py -3 .\lab.py analyze --allow-hosted-api --input .\results\seed-2026-run --out .\results\analysis
```

Artifacts include `redacted-input.json`, `analysis-review.json`, and `analysis-report.md`. Review the redacted input before sharing results with any provider.

## Bounded exploration

Exploration is limited to one or two rounds. Each round proposes registered fixtures, runs accepted cases with the offline fake backend, then requests a separate analysis. The hard total cap is four hosted requests. `--dry-run` makes one planner request and writes a policy review without executing fixtures or calling the analyst:

```powershell
py -3 .\lab.py explore --allow-hosted-api --rounds 2 --cases-per-round 5 --seed 2026 --out .\results\explore --dry-run
```

Remove `--dry-run` only when you want accepted synthetic scenarios to run through the local Rust fake backend. This still does not start a RustingStrata server or invoke actual tools or GPU inference.

## Stage 3: adaptive parameterized exploration

Stage 3 adds a distinct registry of parameterized synthetic templates. The planner can vary only registered values for `search_count_wrong_type`, `file_read_missing_path`, `http_method_invalid_enum`, `conflicting_arguments`, `nested_json_structure`, `duplicate_fields`, `unicode_file_path`, `search_count_range`, `retry_exhaustion`, and `no_tool_response`. The local policy materializes each accepted case; the existing Rust repair state machine runs with fixed synthetic generations; Python independently grades schema and intent. A separate analyst sees only locally graded aggregates and may suggest registered template families for the next round. Neither model can set oracle results or execute tools.

The default limits are five rounds, five proposals per round, ten hosted calls total (at most planner + analyst per round), 1,000 output tokens per request, 300 seconds, and $0.01 estimated spend. All can be lowered, but the implementation rejects values above its hard caps. The provider must have exact published pricing configured locally for preflight; no automatic retry occurs. `--allow-hosted-api` is required even for dry-run, but dry-run does not read credentials or contact a provider.

First inspect the limits without provider access:

```powershell
py -3 .\lab.py adaptive-explore --allow-hosted-api --dry-run --out .\results\stage3-dry-run
```

Run requires `AI_TEST_LAB_MODEL` and the configured API-key environment variable from the previous section. It submits synthetic registry metadata and redacted outcome aggregates to the hosted provider, then executes only offline mock cases:

```powershell
py -3 .\lab.py adaptive-explore --allow-hosted-api --rounds 2 --cases-per-round 3 --max-requests 4 --max-output-tokens 1000 --max-duration-seconds 120 --max-spend-usd 0.01 --seed 2026 --out .\results\adaptive-run
```

Review `config.json`, `proposals.jsonl`, `results.jsonl`, `coverage.json`, `report.json`, and `report.md`. Hypotheses are inert metadata and are not inserted into test prompts. The ambiguous two-path fixture expects a rejection; a schema-valid guessed path is an oracle failure. A quoted path is exact, so punctuation inside its quotes belongs to the filename and adjacent sentence punctuation does not. Unquoted path punctuation is preserved as data; if that exact path is not the candidate, the lab does not silently remove punctuation to guess. HTTP method fixtures are checked against the registered tool schema (`GET` and `POST`). Duplicate JSON keys are rejected before a compact response is interpreted. Stage 3 hosted execution remains opt-in and was not performed as part of offline development verification.

## Prepared live-inference probe (not run)

`live_probe.py` can submit a few locally policy-approved synthetic cases to an already running, isolated RustingStrata compact-v1 endpoint. It never starts a server, executes returned tools, retries HTTP requests, writes prompts/arguments/raw replies, or accepts a non-loopback host. It defaults to port 18081 and refuses the usual production port 8080. The script requires an explicit `--allow-live-inference`, a local model name, and `STRATA_API_KEY`; the key is read from the environment and is never printed or saved. A real run may use GPU and must be separately approved.

The checked-in `examples/live-probe-proposals.json` shows the required input shape. Prepare an approved Stage 3 proposal JSON file with `{"proposals":[...]}` using only `adaptive-explore`'s registered templates, then run (only after explicit approval):

```powershell
$env:STRATA_API_KEY = "your-local-server-key"
py -3 .\live_probe.py --allow-live-inference --base-url http://127.0.0.1:18081/v1 --model Qwen3-4B --proposals .\examples\live-probe-proposals.json --out .\results\live-probe.json
```

The probe records HTTP success, response usage/timing, schema and semantic grading, plus a bounded summary of tool names and argument hashes. It records `repair_attempts` only if the API returns that field; success alone does not prove that a repair occurred. Tool calls are treated as inert model output and never dispatched. This small probe is not a benchmark and its endpoint must be a separate, manually started test server with no connected tool executor.

## Prepared 4B versus 8B comparison

`run-stage4-model-size-comparison.ps1` prepares an 11-scenario native / compact Phase 1 / compact Phase 2 comparison. It starts one loopback server at a time, uses matched `--ctx 4096 --kv f16`, disables fault injection, replays only fixture-owned results, verifies matching OpenAI call/result IDs, runs one equivalent no-tool warmup per protocol, randomizes variant order per scenario turn, and verifies process/port cleanup. It defaults to the local Qwen3 4B Instruct 2507 Q5_K_M and Qwen3 8B Q4_K_M GGUF paths. Quantization differs, so results cannot isolate parameter count by itself. Each model run has a 95% VRAM stop limit and a ten-minute time cap; preflight refuses GPU utilization at or above 85% unless the lower-level script is explicitly given `--allow-high-gpu-utilization`.

To start both runs, only after an idle-GPU preflight and explicit approval for live inference:

```powershell
.\run-stage4-model-size-comparison.ps1 -AllowLiveInference
```

The wrapper writes one JSON and Markdown result per model under `results`. This is a bounded comparison, not a repeated benchmark. The separate 32K experiment is not represented as complete: it needs a genuinely long, task-relevant synthetic conversation and an independent memory preflight before enabling `--ctx 32768 --kv q8`. No live model comparison has been run as part of oracle correction.

## Stage 4 multi-turn validation

The offline multi-turn suite exercises the compiled Rust compact parser/repair state machine with deterministic fake generations, then grades each conversation with a fixture-owned schema and semantic oracle. The registered corpus covers search→fetch→answer, explicit and missing file paths, repair continuation, ordered multi-tool use, quoted/no-read intent, ambiguity, adversarial synthetic feedback, duplicate-call bounds, context retention, repair exhaustion, clarification followed by a user choice, wrong search counts, and latest-instruction precedence. It executes only fixture-defined mock feedback; no tools, server, GPU, or hosted APIs are used.

Run it from this directory:

```powershell
py -3 .\multiturn_runner.py --out .\results\stage4-offline-validation
py -3 -m unittest -v test_multiturn test_live_multiturn_probe test_compare_stage4_protocols
```

Each Rust backend batch is bounded to five conversations and each conversation to three assistant turns. `results.jsonl`, `traces.jsonl`, `summary.json`, and `report.md` are produced. Token/timing figures are synthetic accounting values. `run-stage4-live-probe.ps1` is the controlled live runner for at most three scenarios. It uses a 98% VRAM limit, allows high GPU utilization only with explicit opt-in, caps total startup plus inference at 15 minutes, uses the existing non-default Rust fault injector for one repair, and verifies cleanup. The first attempt stopped during CUDA startup at 96% utilization; the second loaded the model but never passed the loopback health check. Neither sent a completion request. See `results/stage4-live-multiturn-20261205.md` and `results/stage4-live-multiturn-20261205-98pct.md`. Because the API does not expose the pre-injection model proposal or detailed validation issue, the client records first-pass correctness as `not_observable` and requires the local injector log to confirm application. The ambiguous-path case only passes after an actual no-call clarification; HTTP/parser errors and schema-valid file calls fail the semantic oracle. It only calls loopback on a non-8080 port and never dispatches tool calls. See [STAGE4A_ORACLE_CORRECTIONS.md](../../docs/STAGE4A_ORACLE_CORRECTIONS.md), [MULTITURN_VALIDATION.md](MULTITURN_VALIDATION.md), and [CANARY_ROLLOUT_AND_ROLLBACK.md](CANARY_ROLLOUT_AND_ROLLBACK.md). Stage 4B is a rollout/rollback design only; no canary is enabled.

## One-shot OpenAI cost baseline

For a single planning + analysis cycle with a published-price preflight, use:

```powershell
py -3 .\openai_cost_baseline.py --allow-hosted-api
```

Run it in the same PowerShell process where `AI_TEST_LAB_MODEL` and `OPENAI_API_KEY` are set. It pins the official OpenAI endpoint, requires a model with an exact published pricing entry, caps the cycle at two API requests, caps each completion at 1,000 tokens, limits proposals to five, and preflights a worst-case two-call cost and token bound. It writes `OPENAI_COST_BASELINE.md` and `openai-cost-baseline.json` in this directory. The accepted plan runs only against the offline fake backend. A provider failure is never retried.

## Fixture corpus and results

Fixtures cover recoverable schema faults, terminal and ambiguous failures, unauthorized tool changes, quoted tool-shaped content, and schema-valid semantic mismatches. The planner sees registered fixture metadata but not fixture prompts or expected arguments. The oracle loads expected truth from the local registry. Synthetic token and timing counters validate aggregation only; they are not real model measurements.

`examples/hosted-proposal-review.md` is a deterministic local illustration of the accepted/rejected proposal report format. It uses a mock planner response and makes no hosted API call. Actual hosted runs write their own review report under the requested output path.

## Current limits

The provider must be OpenAI-compatible and support strict JSON Schema structured outputs. The Stage 3 planner can vary only the ten registered templates; it cannot create new executable scenarios, arbitrary prompts, tools, paths, URLs, commands, oracle rules, or budgets. Stage 3 demonstrates adaptive design only within that intentionally small universe. It uses no real RustingStrata inference, GPU, network tools, or real-tool execution; production-reliability conclusions require a separately approved isolated live-inference stage.
