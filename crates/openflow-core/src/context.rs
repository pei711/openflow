//! Layered context governance, bidirectional tool-call/result closure,
//! dynamic token budgeting, pressure-aware snipping/pruning, and structured
//! compaction (6 fields + last 2 raw turns preserved).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(text.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }

    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(text.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: Some(text.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }

    pub fn tool_result(call_id: impl Into<String>, name: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(text.into()),
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
            name: Some(name.into()),
            reasoning_content: None,
        }
    }
}

/// Conservative character-to-token estimator that handles ASCII and CJK text.
pub fn estimate_tokens(text: &str) -> usize {
    let mut ascii_chars = 0usize;
    let mut non_ascii_chars = 0usize;
    for ch in text.chars() {
        if ch.is_ascii() {
            ascii_chars += 1;
        } else {
            non_ascii_chars += 1;
        }
    }
    let ascii_toks = (ascii_chars + 3) / 4;
    let cjk_toks = non_ascii_chars; // conservative ~1 token per CJK char
    ascii_toks + cjk_toks
}

pub fn estimate_message_tokens(msg: &ChatMessage) -> usize {
    let mut total = 4; // structural role/framing overhead
    if let Some(c) = &msg.content {
        total += estimate_tokens(c);
    }
    if let Some(r) = &msg.reasoning_content {
        total += estimate_tokens(r);
    }
    for tc in &msg.tool_calls {
        total += 6 + estimate_tokens(&tc.name) + estimate_tokens(&tc.arguments.to_string());
    }
    total
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextBudget {
    pub context_window: usize,
    pub reserve_output: usize,
    pub safety_margin: usize,
}

impl Default for ContextBudget {
    fn default() -> Self {
        Self {
            context_window: 32_768,
            reserve_output: 4_096,
            safety_margin: 1_024,
        }
    }
}

impl ContextBudget {
    pub fn max_prompt_tokens(&self) -> usize {
        self.context_window
            .saturating_sub(self.reserve_output)
            .saturating_sub(self.safety_margin)
    }
}

/// Six-field structured compaction block emitted when context pressure requires
/// folding older turns without losing active engineering constraints.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct StructuredCompact {
    pub goal: String,
    pub constraints: Vec<String>,
    pub files: Vec<String>,
    pub decisions: Vec<String>,
    pub blockers: Vec<String>,
    pub next_steps: Vec<String>,
}

impl StructuredCompact {
    pub fn render(&self) -> String {
        let fmt_list = |items: &[String]| -> String {
            if items.is_empty() {
                "- (none)".to_string()
            } else {
                items
                    .iter()
                    .map(|i| format!("- {i}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            }
        };
        format!(
            "[Structured Compact]\nGoal: {}\nConstraints:\n{}\nFiles:\n{}\nDecisions:\n{}\nBlockers:\n{}\nNext Steps:\n{}",
            if self.goal.trim().is_empty() {
                "(ongoing)"
            } else {
                self.goal.trim()
            },
            fmt_list(&self.constraints),
            fmt_list(&self.files),
            fmt_list(&self.decisions),
            fmt_list(&self.blockers),
            fmt_list(&self.next_steps),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrimOutcome {
    pub history: Vec<ChatMessage>,
    pub included_ids: Vec<usize>,
    pub estimated_tokens: usize,
    pub max_prompt_tokens: usize,
    pub ok: bool,
    pub over_by: usize,
    pub warnings: Vec<String>,
}

pub struct HistoryTrimmer;

impl HistoryTrimmer {
    /// Enforce bidirectional adjacency closure between assistant `tool_calls`
    /// and `tool` result messages, and trim anything prior to the first `user`
    /// message so history never starts mid-tool-exchange.
    pub fn canonical_ids(messages: &[ChatMessage], ids: &[usize]) -> Vec<usize> {
        let mut selected: BTreeSet<usize> = ids
            .iter()
            .copied()
            .filter(|&i| i < messages.len())
            .collect();

        let mut parent_by_call: HashMap<String, usize> = HashMap::new();
        let mut results_by_call: HashMap<String, Vec<usize>> = HashMap::new();

        for (idx, msg) in messages.iter().enumerate() {
            if msg.role == "assistant" {
                for tc in &msg.tool_calls {
                    if !tc.id.is_empty() {
                        parent_by_call.insert(tc.id.clone(), idx);
                    }
                }
            }
            if msg.role == "tool" {
                if let Some(cid) = &msg.tool_call_id {
                    if !cid.is_empty() {
                        results_by_call.entry(cid.clone()).or_default().push(idx);
                    }
                }
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for (call_id, &parent_idx) in &parent_by_call {
                let rids = results_by_call.get(call_id);
                if selected.contains(&parent_idx) {
                    if let Some(list) = rids {
                        for &rid in list {
                            if selected.insert(rid) {
                                changed = true;
                            }
                        }
                    }
                }
                if let Some(list) = rids {
                    if list.iter().any(|rid| selected.contains(rid)) && selected.insert(parent_idx) {
                        changed = true;
                    }
                }
            }
        }

        let ordered: Vec<usize> = selected.into_iter().collect();
        if let Some(pos) = ordered.iter().position(|&mid| messages[mid].role == "user") {
            ordered[pos..].to_vec()
        } else {
            Vec::new()
        }
    }

    /// Return all structural tool-call pairing errors in `messages`.
    pub fn structural_errors(messages: &[ChatMessage]) -> Vec<String> {
        let mut errors = Vec::new();
        let mut open_calls: HashSet<String> = HashSet::new();

        for msg in messages {
            if msg.role == "assistant" {
                for tc in &msg.tool_calls {
                    if !tc.id.is_empty() {
                        open_calls.insert(tc.id.clone());
                    }
                }
            }
            if msg.role == "tool" {
                let cid = msg.tool_call_id.as_deref().unwrap_or("");
                if !open_calls.remove(cid) {
                    errors.push(format!("tool result {cid} has no parent assistant tool_call"));
                }
            }
        }

        if !open_calls.is_empty() {
            let mut missing: Vec<String> = open_calls.into_iter().collect();
            missing.sort();
            errors.push(format!("assistant tool_calls missing results: {missing:?}"));
        }
        errors
    }

    pub fn turn_groups(messages: &[ChatMessage], ids: &[usize]) -> Vec<Vec<usize>> {
        let mut groups = Vec::new();
        let mut current = Vec::new();
        for &mid in ids {
            if messages[mid].role == "user" && !current.is_empty() {
                groups.push(current);
                current = Vec::new();
            }
            current.push(mid);
        }
        if !current.is_empty() {
            groups.push(current);
        }
        groups
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GovernRequest {
    pub system_rules: String,
    #[serde(default)]
    pub active_request: String,
    #[serde(default)]
    pub working_memory: String,
    #[serde(default)]
    pub recalled_memories: Vec<String>,
    #[serde(default)]
    pub skills: Vec<String>,
    #[serde(default)]
    pub history: Vec<ChatMessage>,
    #[serde(default)]
    pub budget: ContextBudget,
    #[serde(default)]
    pub protect_recent_turns: usize,
    #[serde(default)]
    pub constraints: Vec<String>,
    #[serde(default)]
    pub touched_files: Vec<String>,
    #[serde(default)]
    pub decisions: Vec<String>,
    #[serde(default)]
    pub blockers: Vec<String>,
    #[serde(default)]
    pub next_steps: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GovernedContext {
    pub messages: Vec<ChatMessage>,
    pub estimated_tokens: usize,
    pub max_prompt_tokens: usize,
    pub ok: bool,
    pub over_by: usize,
    pub pressure_stage: String,
    pub snipped_tool_outputs: usize,
    pub pruned_turns: usize,
    pub compacted: Option<StructuredCompact>,
    pub warnings: Vec<String>,
}

pub struct ContextGovernor;

impl ContextGovernor {
    /// Assemble layered prompt context within dynamic token budget using
    /// staged pressure relief:
    /// 1. `normal` — fits as-is.
    /// 2. `snipped` — truncate verbose older tool outputs outside protected turns.
    /// 3. `pruned` — drop low-priority recalled memories/skills if still over.
    /// 4. `compacted` — fold oldest unprotected turns into 6-field `StructuredCompact`
    ///    while preserving the last `protect_recent_turns` (default 2) raw turns.
    pub fn assemble(req: &GovernRequest) -> GovernedContext {
        let max_prompt = req.budget.max_prompt_tokens();
        let keep_recent = if req.protect_recent_turns == 0 {
            2
        } else {
            req.protect_recent_turns
        };

        let mut warnings = Vec::new();
        let mut snipped_tool_outputs = 0usize;
        let mut pruned_turns = 0usize;
        let mut compacted: Option<StructuredCompact> = None;
        let mut stage = "normal".to_string();

        let all_ids: Vec<usize> = (0..req.history.len()).collect();
        let canon_ids = HistoryTrimmer::canonical_ids(&req.history, &all_ids);
        let mut history: Vec<ChatMessage> =
            canon_ids.iter().map(|&i| req.history[i].clone()).collect();

        let mut memories = req.recalled_memories.clone();
        let mut skills = req.skills.clone();

        let build_messages =
            |hist: &[ChatMessage], mems: &[String], sks: &[String], compact: &Option<StructuredCompact>| {
                let mut out = Vec::new();
                let mut sys_parts = Vec::new();
                if !req.system_rules.trim().is_empty() {
                    sys_parts.push(req.system_rules.trim().to_string());
                }
                if !req.working_memory.trim().is_empty() {
                    sys_parts.push(format!("## Working Memory\n{}", req.working_memory.trim()));
                }
                if !mems.is_empty() {
                    sys_parts.push(format!(
                        "## Recalled Memories\n{}",
                        mems.iter()
                            .enumerate()
                            .map(|(i, m)| format!("{}. {m}", i + 1))
                            .collect::<Vec<_>>()
                            .join("\n")
                    ));
                }
                if !sks.is_empty() {
                    sys_parts.push(format!("## Active Skills\n{}", sks.join("\n\n")));
                }
                if let Some(c) = compact {
                    sys_parts.push(c.render());
                }
                if !sys_parts.is_empty() {
                    out.push(ChatMessage::system(sys_parts.join("\n\n")));
                }
                out.extend(hist.iter().cloned());
                if !req.active_request.trim().is_empty() {
                    out.push(ChatMessage::user(req.active_request.trim()));
                }
                out
            };

        let measure = |msgs: &[ChatMessage]| -> usize {
            msgs.iter().map(estimate_message_tokens).sum()
        };

        let mut assembled = build_messages(&history, &memories, &skills, &compacted);
        let mut tokens = measure(&assembled);

        // Stage 2: Snip verbose tool outputs in older (unprotected) turns.
        if tokens > max_prompt {
            let idx_all: Vec<usize> = (0..history.len()).collect();
            let groups = HistoryTrimmer::turn_groups(&history, &idx_all);
            let protected_start = if groups.len() > keep_recent {
                groups[groups.len() - keep_recent][0]
            } else {
                0
            };

            for (idx, msg) in history.iter_mut().enumerate() {
                if idx >= protected_start {
                    break;
                }
                if msg.role == "tool" {
                    if let Some(c) = &msg.content {
                        if c.chars().count() > 240 {
                            let head: String = c.chars().take(180).collect();
                            msg.content = Some(format!(
                                "{head}\n...[snipped {} chars under context pressure]",
                                c.chars().count() - 180
                            ));
                            snipped_tool_outputs += 1;
                        }
                    }
                }
            }
            if snipped_tool_outputs > 0 {
                stage = "snipped".into();
                warnings.push(format!("snipped {snipped_tool_outputs} old tool output(s)"));
                assembled = build_messages(&history, &memories, &skills, &compacted);
                tokens = measure(&assembled);
            }
        }

        // Stage 3: Drop optional skills / recalled memories if still above budget.
        if tokens > max_prompt && !skills.is_empty() {
            skills.clear();
            stage = "pruned".into();
            warnings.push("dropped optional skills under pressure".into());
            assembled = build_messages(&history, &memories, &skills, &compacted);
            tokens = measure(&assembled);
        }
        while tokens > max_prompt && !memories.is_empty() {
            memories.pop();
            stage = "pruned".into();
            warnings.push("dropped lowest-ranked recalled memory under pressure".into());
            assembled = build_messages(&history, &memories, &skills, &compacted);
            tokens = measure(&assembled);
        }

        // Stage 4: Structured compaction of unprotected older turns, keeping last `keep_recent` raw turns.
        if tokens > max_prompt {
            let idx_all: Vec<usize> = (0..history.len()).collect();
            let groups = HistoryTrimmer::turn_groups(&history, &idx_all);
            if groups.len() > keep_recent {
                let fold_count = groups.len() - keep_recent;
                let mut folded_msgs = Vec::new();
                for group in &groups[..fold_count] {
                    for &mid in group {
                        folded_msgs.push(history[mid].clone());
                    }
                }
                let keep_start = groups[fold_count][0];
                history = history.split_off(keep_start);
                pruned_turns = fold_count;

                let goal = if !req.active_request.trim().is_empty() {
                    req.active_request.trim().to_string()
                } else {
                    folded_msgs
                        .iter()
                        .find(|m| m.role == "user")
                        .and_then(|m| m.content.clone())
                        .unwrap_or_else(|| "(ongoing task)".into())
                };
                let mut decisions = req.decisions.clone();
                for m in &folded_msgs {
                    if m.role == "assistant" {
                        if let Some(c) = &m.content {
                            let snippet: String = c.trim().chars().take(120).collect();
                            if !snippet.is_empty() && decisions.len() < 4 {
                                decisions.push(snippet);
                            }
                        }
                    }
                }

                compacted = Some(StructuredCompact {
                    goal,
                    constraints: req.constraints.clone(),
                    files: req.touched_files.clone(),
                    decisions,
                    blockers: req.blockers.clone(),
                    next_steps: req.next_steps.clone(),
                });
                stage = "compacted".into();
                warnings.push(format!(
                    "compacted {fold_count} older turn(s), preserved last {keep_recent} raw turn(s)"
                ));
                assembled = build_messages(&history, &memories, &skills, &compacted);
                tokens = measure(&assembled);
            }
        }

        let over_by = tokens.saturating_sub(max_prompt);
        let ok = tokens <= max_prompt;
        if !ok {
            warnings.push(format!(
                "context still exceeds budget by {over_by} token(s) after compaction"
            ));
        }

        GovernedContext {
            messages: assembled,
            estimated_tokens: tokens,
            max_prompt_tokens: max_prompt,
            ok,
            over_by,
            pressure_stage: stage,
            snipped_tool_outputs,
            pruned_turns,
            compacted,
            warnings,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_ids_preserves_tool_pair_closure_and_user_start() {
        let msgs = vec![
            ChatMessage::assistant("orphan preamble"),
            ChatMessage::user("check file"),
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: json!({"path": "a.rs"}),
                }],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage::tool_result("c1", "read_file", "contents"),
        ];

        // Selecting only the tool result must pull in its parent assistant call,
        // and without user message id=1 canonical_ids returns empty.
        assert!(HistoryTrimmer::canonical_ids(&msgs, &[3]).is_empty());

        let ids = HistoryTrimmer::canonical_ids(&msgs, &[0, 1, 3]);
        assert_eq!(ids, vec![1, 2, 3]);

        let selected: Vec<ChatMessage> = ids.iter().map(|&i| msgs[i].clone()).collect();
        assert!(HistoryTrimmer::structural_errors(&selected).is_empty());
    }

    #[test]
    fn structural_errors_detects_dangling_and_orphan_calls() {
        let bad = vec![
            ChatMessage {
                role: "assistant".into(),
                content: None,
                tool_calls: vec![ToolCall {
                    id: "c-open".into(),
                    name: "shell_exec".into(),
                    arguments: json!({}),
                }],
                tool_call_id: None,
                name: None,
                reasoning_content: None,
            },
            ChatMessage::tool_result("c-orphan", "shell_exec", "oops"),
        ];
        let errs = HistoryTrimmer::structural_errors(&bad);
        assert_eq!(errs.len(), 2);
    }

    #[test]
    fn governor_compacts_older_turns_and_preserves_last_two_and_constraints() {
        let mut history = Vec::new();
        for i in 0..5 {
            history.push(ChatMessage::user(format!("turn {i} user question {}", "x".repeat(120))));
            history.push(ChatMessage::assistant(format!("turn {i} answer {}", "y".repeat(120))));
        }

        let res = ContextGovernor::assemble(&GovernRequest {
            system_rules: "Follow strict safety.".into(),
            active_request: "finish refactor".into(),
            working_memory: String::new(),
            recalled_memories: vec!["remember A".into()],
            skills: vec!["skill B".into()],
            history,
            budget: ContextBudget {
                context_window: 500,
                reserve_output: 100,
                safety_margin: 50,
            },
            protect_recent_turns: 2,
            constraints: vec!["Never touch user .git".into()],
            touched_files: vec!["src/lib.rs".into()],
            decisions: vec!["Use RRF k=60".into()],
            blockers: vec![],
            next_steps: vec!["Run cargo test".into()],
        });

        assert_eq!(res.pressure_stage, "compacted");
        assert_eq!(res.pruned_turns, 3);
        let compact = res.compacted.expect("compact block must exist");
        assert_eq!(compact.constraints, vec!["Never touch user .git"]);
        let rendered = compact.render();
        assert!(rendered.contains("Goal:"));
        assert!(rendered.contains("Constraints:"));
        assert!(rendered.contains("Files:"));
        assert!(rendered.contains("Decisions:"));
        assert!(rendered.contains("Blockers:"));
        assert!(rendered.contains("Next Steps:"));
        // Last 2 raw turns (turn 3 and turn 4) remain in assembled messages.
        let joined = res
            .messages
            .iter()
            .filter_map(|m| m.content.as_deref())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("turn 3 user question"));
        assert!(joined.contains("turn 4 answer"));
        assert!(!joined.contains("turn 0 user question"));
    }
}
