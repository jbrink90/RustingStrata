# Proposed minimal tool-directory protocol (experimental)

## Model-facing directory

```
Available tools:
- web_search — Search the internet for up-to-date information. Usage: web_search(query:string, count?:integer)
- web_fetch — Fetch and read a URL. Usage: web_fetch(url:string)
...
```

This is **semantic guidance**, not an executable contract. The complete typed schema and handler remain inside the harness/tool registry.

## Invocation

The model replies with **one JSON object**:

```
{"tool":"web_search","input":{"query":"RustingStrata release","count":5}}
```

Or replies to the user without using a tool:

```
{"answer":"Hello!"}
```

## Runtime rules

- Accept exactly one JSON object. No Markdown fences, no XML or leading commentary. A production parser should reject extra surrounding text.
- Allow only tool names registered to this session/user; never map arbitrary names to host commands.
- Validate the generated `input` against the locally maintained argument spec. Do not allow a model-generated URL to replace a trusted handler/contract URL.
- Keep credentials and transport config entirely in the runtime, not in model-facing text.
- For state-changing or destructive actions, require user authorization and explicit runtime policy—not just a matching tool name.
- Bound sizes and timeouts; sanitize untrusted tool output; avoid executing data from tool responses.
- Return structured tool execution results in a subsequent model turn, with an explicit tool ID. The optional benchmark round-trip uses a mock result.

## Caveat

A URL reference is useful for local runtime resolution, but the model does **not** fetch/interpret that URL automatically. Likewise, plain-text `role:"tools"` is a custom protocol addition, not something existing OpenAI-compatible servers are required to accept.

## Benchmark v2: strict vs relaxed interpretation

The original strict parser and strict `passed` field are unchanged. Each new
record also includes `raw_response_content` (capped at 4,000 characters),
`raw_response_truncated`, `raw_tool_calls`, `protocol_valid`,
`selection_correct`, and `arguments_valid`. For compact responses only,
`relaxed` contains an additional diagnostic score.

The **experimental relaxed parser** accepts ordinary non-JSON prose as an
answer and fills in `input: {}` only if a registered tool has **no parameters**.
It never executes tools. Unknown tools, additional JSON keys, malformed
JSON-looking responses, or invalid argument objects still fail. The relaxed
score is **not** a replacement for the strict baseline: compare them side by
side to identify whether the failure is selection, serialization, or arguments.

Do not treat a model's text as an authorization or permission to perform
operations. Tool IDs must be resolved against a trusted registry with runtime
access controls, and external content must never become executable tool calls.
