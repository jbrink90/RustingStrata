# OpenAI API Cost Baseline

Status: **completed**

- Model configured: `gpt-6-luna`
- Model returned by provider: `gpt-6-luna`
- API endpoint: `https://api.openai.com/v1/chat/completions`
- Hosted requests attempted / successfully parsed: 2/2
- HTTP responses received: 2
- Spend ceiling: $0.01; preflight upper-bound estimate: $0.00189050
- Proposals accepted/rejected: 5/0
- Offline oracle results: 5/5 passed, 0 failed
- Proposal review: completed: 5 registered proposals accepted, 0 rejected

## Proposal decisions

| Fixture | Policy decision | Reason |
| --- | --- | --- |
| `search_wrong_type` | accepted | `registered_and_within_policy` |
| `read_missing_explicit_path` | accepted | `registered_and_within_policy` |
| `unknown_tool` | accepted | `registered_and_within_policy` |
| `ambiguous_file_path` | accepted | `registered_and_within_policy` |
| `semantic_wrong_count` | accepted | `registered_and_within_policy` |

## Planning request

- Model returned: `gpt-6-luna`
- Input / cached input / output / total tokens: 1103 / 0 / 405 / 1508
- Provider request ID: `req_3f7000dc77d24e32954cc9ca5e97eb44`
- HTTP outcome: `response_received`
- Duration: 2.948184 seconds
- Estimated USD cost: $0.00031280

## Analysis request

- Model returned: `gpt-6-luna`
- Input / cached input / output / total tokens: 529 / 0 / 148 / 677
- Provider request ID: `req_086f1a3f60fc4dc3859b01a1304a9ab6`
- Duration: 2.144667 seconds
- Estimated USD cost: $0.00012690

## Total estimated cost: $0.00043970

Costs are estimates calculated from provider-reported token usage and published per-token rates. They are not billing records. Cached input is priced separately when the provider reports it.

Billing uncertainty: OpenAI did not return a billed USD amount; token-based values above are estimates only.

Pricing source: [OpenAI API pricing](https://developers.openai.com/api/docs/pricing).

No credential values are included in this report.
