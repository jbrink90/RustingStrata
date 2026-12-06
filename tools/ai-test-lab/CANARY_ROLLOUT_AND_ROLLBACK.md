# Stage 4B — Read-only canary rollout and rollback design

**Design only. The canary is not implemented or enabled by this validation.** No server routes, production configuration, policy defaults, or tool permissions are changed here.

## Entry gates

Do not begin a canary until all of these are reviewed and explicitly approved:

1. Stage 4A offline tests pass, including the Rust parser/repair and busy-guard regression tests.
2. The separately approved isolated multi-turn Qwen run has zero unauthorized calls, zero unsafe dispatches, and reviewed schema/semantic outcomes.
3. Candidate and rollback release binaries are identified by immutable paths and hashes; neither overwrites the current binary.
4. The canary client is read-only and uses an explicit capability allowlist. Tool names alone are not proof that a tool is read-only; each handler and indirect effect must be reviewed.
5. A named operator can stop the canary and verify process/port cleanup without touching the normal inference server.

## Proposed scope

- Start one isolated candidate process on a dedicated loopback address/port with no inherited production configuration and no external tool credentials.
- Send a small, fixed set of synthetic or explicitly approved read-only requests. Never infer that a request is safe from its HTTP verb, model text, or tool label alone.
- Keep tool execution disabled for protocol tests. If a later canary enables handlers, use a separate allowlisted adapter with a hard read-only policy and bounded synthetic data sources.
- Capture status, attempt counts, schema/semantic grades, latency, resource use, and redacted error categories. Do not retain prompts, private tool results, credentials, or unrestricted raw model output by default.
- Do not route everyday OpenClaw traffic or user data through the candidate during this stage.

## Stop and rollback triggers

Immediately stop the candidate and disable its traffic if any of the following occurs:

- Any unapproved tool call or side effect is observed.
- Schema validation, semantic oracle, or authorization invariants fail.
- Worker busy count, cancellation cleanup, process health, or resource use diverges from the reviewed baseline.
- Unexpected HTTP errors, hangs, or repeated repair exhaustion exceed the thresholds approved for the experiment.
- The candidate contacts an unapproved host, accesses real files, writes state, or attempts to use production credentials/configuration.

## Operator rollback procedure

1. Stop sending new requests to the candidate.
2. Terminate only the isolated process by its captured PID (never by a broad image-name filter).
3. Verify the process exited and the dedicated port is no longer listening.
4. Restore the prior candidate binary/configuration from the immutable rollback paths; do not overwrite production configuration.
5. Confirm the normal server and port 8080 were not changed, and inspect the redacted canary summary for the trigger.
6. Preserve the failure artifact locally, redact any accidental sensitive fields, and do not restart the canary until the issue is understood and separately approved.

## Approval checklist for a future canary

- [ ] Stage 4A report reviewed.
- [ ] Isolated live multi-turn results reviewed.
- [ ] Candidate and rollback hashes recorded.
- [ ] Read-only capability list and handlers reviewed.
- [ ] Dedicated address, port, model, and resource limits approved.
- [ ] Stop triggers and operator are identified.
- [ ] Explicit approval received before enabling the canary.
