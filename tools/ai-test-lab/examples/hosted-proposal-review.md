This is a deterministic mock-provider illustration; no hosted request was made.

# Mock Hosted Proposal Policy Review

Accepted: 1; rejected: 3.

| Proposal | Fixture | Decision | Policy result |
| ---: | --- | --- | --- |
| 1 | `search_conflicting_counts` | accepted | `registered_and_within_policy` |
|  |  | Hypothesis | Conflicting requested counts should remain an ambiguity test. |
| 2 | `(unregistered)` | rejected | `unknown_fixture` |
| 3 | `http_conflicting_methods` | rejected | `tool_not_registered` |
| 4 | `search_two_candidate_counts` | rejected | `budget_violation` |

A proposal is eligible for offline execution only after deterministic local policy accepts it. The provider does not supply expected outcomes, and the independent oracle remains authoritative.
