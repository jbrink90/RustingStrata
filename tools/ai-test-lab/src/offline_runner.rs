//! Offline-only adapter that exercises RustingStrata's real compact repair state machine with seeded fake output.
//! It never loads a model, starts a server, or dispatches returned tool calls.

use anyhow::{Context, bail};
use rusting_strata::chat::{CompactAttempt, CompactReply, Json as StrataJson, repair_compact_reply};
use serde_json::{Value, json};
use std::{env, fs, io::{self, Write}};

fn attempt(raw: String, repair: bool) -> CompactAttempt {
    CompactAttempt {
        raw,
        // Deliberately synthetic counters let the coordinator assert aggregation across fake attempts.
        prompt_tokens: if repair { 23 } else { 17 },
        completion_tokens: if repair { 7 } else { 5 },
        cached_tokens: if repair { 3 } else { 2 },
        prefill_ms: if repair { 2.3 } else { 1.7 },
        decode_ms: if repair { 0.7 } else { 0.5 },
    }
}

fn proposal_tool(raw: &str) -> Option<String> {
    let value: Value = serde_json::from_str(raw).ok()?;
    let object = value.as_object()?;
    match object.get("action").and_then(Value::as_str) {
        Some("answer") => None,
        Some("call" | "tool_call") => object.get("tool")?.as_str().map(str::to_owned),
        Some(name) => Some(name.to_owned()),
        None => object.get("tool")?.as_str().map(str::to_owned),
    }
}

fn run_case(case: &Value) -> anyhow::Result<Value> {
    let case_id = case["case_id"].as_str().context("case_id must be a string")?;
    let fixture_id = case["fixture_id"].as_str().context("fixture_id must be a string")?;
    let user_text = case["user_text"].as_str().context("user_text must be a string")?;
    let tools_json = case["tools"].as_array().context("tools must be an array")?;
    let tools: Vec<StrataJson> = tools_json.iter().cloned().map(serde_json::from_value).collect::<Result<_, _>>()?;
    let first_raw = case["initial_raw"].as_str().context("initial_raw must be a string")?.to_owned();
    let initial_tool = proposal_tool(&first_raw);
    let repair_raw = case["repair_raw"].as_str().unwrap_or_default().to_owned();
    let repair_error = case["repair_error"].as_bool().unwrap_or(false);
    let max_retries = case["max_retries"].as_u64().context("max_retries must be an integer")? as usize;
    let first = attempt(first_raw, false);
    let first_for_metrics = first.clone();
    let mut repair_calls = 0usize;
    let mut generated_attempts = Vec::new();
    let result = repair_compact_reply(first, &tools, user_text, max_retries, |_failure, _previous| {
        repair_calls += 1;
        if repair_error { bail!("seeded fake generation failure"); }
        let generated = attempt(repair_raw.clone(), true);
        generated_attempts.push(generated.clone());
        Ok(generated)
    });

    let (status, failure_class, retryable, final_tool, final_arguments, final_answer, attempts) = match result {
        Err(error) if repair_calls > 0 => ("generation_error", Some(format!("{error:#}")), None, None, None,
            None, vec![first_for_metrics.clone()]),
        Err(error) => return Err(error),
        Ok(Ok(result)) => {
            let rusting_strata::chat::CompactRepairResult { reply, attempts, .. } = result;
            let (tool, arguments, answer) = match reply {
                CompactReply::Call { name, arguments } => (Some(name), Some(serde_json::from_str::<Value>(&arguments)?), None),
                CompactReply::Answer(content) => (None, None, Some(content)),
            };
            ("valid", None, None, tool, arguments, answer, attempts)
        }
        Ok(Err(failure)) => {
            let mut attempts = vec![first_for_metrics.clone()];
            attempts.extend(generated_attempts);
            ("rejected", Some(failure.class), Some(failure.retryable), None, None, None, attempts)
        }
    };

    let per_attempt: Vec<Value> = attempts.iter().map(|a| json!({
        "prompt_tokens": a.prompt_tokens, "completion_tokens": a.completion_tokens,
        "cached_tokens": a.cached_tokens, "prefill_ms": a.prefill_ms, "decode_ms": a.decode_ms
    })).collect();
    let prompt_tokens: usize = attempts.iter().map(|a| a.prompt_tokens).sum();
    let completion_tokens: usize = attempts.iter().map(|a| a.completion_tokens).sum();
    let cached_tokens: usize = attempts.iter().map(|a| a.cached_tokens).sum();
    let prefill_ms: f64 = attempts.iter().map(|a| a.prefill_ms).sum();
    let decode_ms: f64 = attempts.iter().map(|a| a.decode_ms).sum();
    let repair_proposal_tool = if repair_calls > 0 && !repair_raw.is_empty() { proposal_tool(&repair_raw) } else { None };
    let candidate_tool = repair_proposal_tool.or_else(|| initial_tool.clone());
    Ok(json!({
        "case_id": case_id, "fixture_id": fixture_id,
        "status": status,
        "failure_class": failure_class, "retryable": retryable,
        "repair_attempts": repair_calls, "initial_tool": initial_tool, "candidate_tool": candidate_tool,
        "final_tool": final_tool, "final_arguments": final_arguments, "final_answer": final_answer,
        "attempts": per_attempt, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens, "prefill_ms": prefill_ms, "decode_ms": decode_ms,
        "usage_source": "seeded fake backend; synthetic counters"
    }))
}

fn main() -> anyhow::Result<()> {
    let input = env::args().nth(1).context("usage: ai-test-lab-offline <execution-input.json>")?;
    let raw = fs::read_to_string(&input).with_context(|| format!("read offline input {}", input))?;
    let cases: Vec<Value> = serde_json::from_str(&raw).context("offline input must be a JSON array")?;
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for case in &cases {
        let result = run_case(case)?;
        serde_json::to_writer(&mut out, &result)?;
        out.write_all(b"\n")?;
    }
    Ok(())
}
