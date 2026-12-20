//! Dimension 4 — Context quality evaluation comparing:
//! - Arm A (`naive_threshold_truncation`): drops oldest messages until fitting budget
//! - Arm B (`openflow_layered_governance`): runs real `ContextGovernor::assemble`
//!   and checks tool-call/result structural integrity via `HistoryTrimmer`.

use openflow_core::{
    context::{estimate_message_tokens, GovernRequest},
    ChatMessage, ContextBudget, ContextGovernor, HistoryTrimmer, ToolCall,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextArmMetrics {
    pub constraint_retention_rate: f64,
    pub tokens: usize,
    pub structural_valid: bool,
    pub stage: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextScenarioResult {
    pub id: String,
    pub baseline: ContextArmMetrics,
    pub treatment: ContextArmMetrics,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextEvalReport {
    pub total_scenarios: usize,
    pub baseline_constraint_retention: f64,
    pub treatment_constraint_retention: f64,
    pub constraint_retention_delta: f64,
    pub baseline_avg_tokens: f64,
    pub treatment_avg_tokens: f64,
    pub token_savings_pct: f64,
    pub treatment_structural_validity_rate: f64,
    pub baseline_structural_validity_rate: f64,
    pub scenarios: Vec<ContextScenarioResult>,
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn retention_rate(messages: &[ChatMessage], constraints: &[String]) -> f64 {
    if constraints.is_empty() {
        return 1.0;
    }
    let joined = messages
        .iter()
        .filter_map(|m| m.content.as_deref())
        .collect::<Vec<_>>()
        .join("\n");
    let kept = constraints.iter().filter(|c| joined.contains(c.as_str())).count();
    round4(kept as f64 / constraints.len() as f64)
}

/// Naive baseline: blindly drop oldest non-system messages one by one until the
/// estimated token count drops within `max_prompt`. Can orphan tool results and
/// drop early hard constraints.
fn naive_threshold_truncate(
    system_rules: &str,
    history: &[ChatMessage],
    active_request: &str,
    max_prompt: usize,
) -> (Vec<ChatMessage>, usize, bool) {
    let mut kept: Vec<ChatMessage> = history.to_vec();
    let sys = ChatMessage::system(system_rules);
    let active = ChatMessage::user(active_request);

    let measure = |h: &[ChatMessage]| -> usize {
        estimate_message_tokens(&sys)
            + h.iter().map(estimate_message_tokens).sum::<usize>()
            + estimate_message_tokens(&active)
    };

    while !kept.is_empty() && measure(&kept) > max_prompt {
        kept.remove(0);
    }

    let valid = HistoryTrimmer::structural_errors(&kept).is_empty();
    let mut out = vec![sys];
    out.extend(kept);
    out.push(active);
    let tokens = out.iter().map(estimate_message_tokens).sum();
    (out, tokens, valid)
}

struct ScenarioFixture {
    id: &'static str,
    constraints: Vec<String>,
    history: Vec<ChatMessage>,
    active_request: &'static str,
    budget: ContextBudget,
}

fn build_fixtures() -> Vec<ScenarioFixture> {
    // Scenario 1: Early constraint + verbose old tool output + recent turns.
    let mut h1 = vec![
        ChatMessage::user("CONSTRAINT_NO_GIT_TOUCH: never modify user .git metadata"),
        ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "read_file".into(),
                arguments: json!({"path": "big.log"}),
            }],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        },
        ChatMessage::tool_result("call_1", "read_file", "LOG ".repeat(240)),
    ];
    for i in 1..=3 {
        h1.push(ChatMessage::user(format!("follow-up question {i} {}", "q".repeat(90))));
        h1.push(ChatMessage::assistant(format!("follow-up answer {i} {}", "a".repeat(90))));
    }

    // Scenario 2: Multi-constraint long coding session.
    let mut h2 = vec![
        ChatMessage::user("CONSTRAINT_RRF_K60 and CONSTRAINT_KEEP_API_SIGNATURE"),
        ChatMessage::assistant("Understood, keeping API signatures and RRF k=60."),
    ];
    for i in 1..=4 {
        h2.push(ChatMessage::user(format!("refactor step {i} {}", "x".repeat(120))));
        h2.push(ChatMessage::assistant(format!("completed step {i} {}", "y".repeat(120))));
    }

    // Scenario 3: Orphan-prone tool call boundary under tight budget.
    let h3 = vec![
        ChatMessage::user("CONSTRAINT_FAIL_CLOSED_SANDBOX"),
        ChatMessage {
            role: "assistant".into(),
            content: None,
            tool_calls: vec![ToolCall {
                id: "c_old".into(),
                name: "search_files".into(),
                arguments: json!({"query": "allow_net"}),
            }],
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        },
        ChatMessage::tool_result("c_old", "search_files", "hit ".repeat(200)),
        ChatMessage::user("now summarize policy"),
        ChatMessage::assistant("Policy rejects empty allowlist."),
        ChatMessage::user("verify test output"),
        ChatMessage::assistant("All tests green."),
    ];

    vec![
        ScenarioFixture {
            id: "verbose_tool_output_with_early_constraint",
            constraints: vec!["CONSTRAINT_NO_GIT_TOUCH".into()],
            history: h1,
            active_request: "finalize patch",
            budget: ContextBudget {
                context_window: 400,
                reserve_output: 100,
                safety_margin: 40,
            },
        },
        ScenarioFixture {
            id: "multi_constraint_long_session",
            constraints: vec!["CONSTRAINT_RRF_K60".into(), "CONSTRAINT_KEEP_API_SIGNATURE".into()],
            history: h2,
            active_request: "finish refactor",
            budget: ContextBudget {
                context_window: 380,
                reserve_output: 100,
                safety_margin: 40,
            },
        },
        ScenarioFixture {
            id: "tool_pair_integrity_under_tight_budget",
            constraints: vec!["CONSTRAINT_FAIL_CLOSED_SANDBOX".into()],
            history: h3,
            active_request: "produce final report",
            budget: ContextBudget {
                context_window: 360,
                reserve_output: 100,
                safety_margin: 40,
            },
        },
    ]
}

pub fn run_context_eval() -> ContextEvalReport {
    let fixtures = build_fixtures();
    let system_rules = "You are OpenFlow. Follow all active constraints strictly.";
    let mut results = Vec::with_capacity(fixtures.len());

    let mut base_ret_sum = 0.0;
    let mut treat_ret_sum = 0.0;
    let mut base_tok_sum = 0usize;
    let mut treat_tok_sum = 0usize;
    let mut base_valid_count = 0usize;
    let mut treat_valid_count = 0usize;

    for f in fixtures {
        let max_prompt = f.budget.max_prompt_tokens();
        let (base_msgs, base_tokens, base_valid) =
            naive_threshold_truncate(system_rules, &f.history, f.active_request, max_prompt);
        let base_ret = retention_rate(&base_msgs, &f.constraints);

        let governed = ContextGovernor::assemble(&GovernRequest {
            system_rules: system_rules.into(),
            active_request: f.active_request.into(),
            working_memory: String::new(),
            recalled_memories: vec![],
            skills: vec![],
            history: f.history,
            budget: f.budget,
            protect_recent_turns: 2,
            constraints: f.constraints.clone(),
            touched_files: vec!["src/lib.rs".into()],
            decisions: vec![],
            blockers: vec![],
            next_steps: vec![],
        });
        let treat_valid = HistoryTrimmer::structural_errors(&governed.messages).is_empty();
        let treat_ret = retention_rate(&governed.messages, &f.constraints);

        base_ret_sum += base_ret;
        treat_ret_sum += treat_ret;
        base_tok_sum += base_tokens;
        treat_tok_sum += governed.estimated_tokens;
        if base_valid {
            base_valid_count += 1;
        }
        if treat_valid {
            treat_valid_count += 1;
        }

        results.push(ContextScenarioResult {
            id: f.id.into(),
            baseline: ContextArmMetrics {
                constraint_retention_rate: base_ret,
                tokens: base_tokens,
                structural_valid: base_valid,
                stage: "naive_truncate".into(),
            },
            treatment: ContextArmMetrics {
                constraint_retention_rate: treat_ret,
                tokens: governed.estimated_tokens,
                structural_valid: treat_valid,
                stage: governed.pressure_stage,
            },
        });
    }

    let n = results.len().max(1) as f64;
    let baseline_constraint_retention = round4(base_ret_sum / n);
    let treatment_constraint_retention = round4(treat_ret_sum / n);
    let baseline_avg_tokens = round4(base_tok_sum as f64 / n);
    let treatment_avg_tokens = round4(treat_tok_sum as f64 / n);
    let token_savings_pct = if baseline_avg_tokens > 0.0 {
        round4((baseline_avg_tokens - treatment_avg_tokens) / baseline_avg_tokens * 100.0)
    } else {
        0.0
    };

    ContextEvalReport {
        total_scenarios: results.len(),
        baseline_constraint_retention,
        treatment_constraint_retention,
        constraint_retention_delta: round4(treatment_constraint_retention - baseline_constraint_retention),
        baseline_avg_tokens,
        treatment_avg_tokens,
        token_savings_pct,
        treatment_structural_validity_rate: round4(treat_valid_count as f64 / n),
        baseline_structural_validity_rate: round4(base_valid_count as f64 / n),
        scenarios: results,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layered_governance_preserves_constraints_and_tool_integrity() {
        let report = run_context_eval();
        assert_eq!(report.total_scenarios, 3);
        assert_eq!(report.treatment_constraint_retention, 1.0);
        assert_eq!(report.treatment_structural_validity_rate, 1.0);
        assert!(report.treatment_constraint_retention > report.baseline_constraint_retention);
    }
}
