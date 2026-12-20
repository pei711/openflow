//! Persistent turn-summary store and hybrid dual-lane retrieval:
//! BM25 (CJK bigrams + ASCII words) + vector cosine lane (dense embeddings when
//! supplied, deterministic TF-IDF cosine fallback), fused via RRF (`k = 60`).

use crate::path_util::atomic_write_bytes;
use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use uuid::Uuid;

pub const SUMMARY_LIMIT: usize = 200;
pub const SUMMARY_CHARS: usize = 800;
pub const DEFAULT_CANDIDATES_PER_LANE: usize = 3;
pub const DEFAULT_FINAL_LIMIT: usize = 3;
pub const RRF_K: f64 = 60.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnSummary {
    pub summary_id: String,
    pub session_key: String,
    pub text: String,
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaneScore {
    pub rank: usize,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalHit {
    pub summary_id: String,
    pub session_key: String,
    pub text: String,
    pub created_at: String,
    pub rrf_score: f64,
    pub lanes: BTreeMap<String, LaneScore>,
}

fn clip(value: &str, limit: usize) -> String {
    let trimmed = value.trim();
    if trimmed.chars().count() <= limit {
        trimmed.to_string()
    } else {
        let keep = limit.saturating_sub(3);
        let prefix: String = trimmed.chars().take(keep).collect();
        format!("{prefix}...")
    }
}

pub fn summarize_turn_extractive(user_message: &str, final_answer: &str) -> String {
    let mut parts = Vec::new();
    let user = clip(user_message, 260);
    let answer = clip(final_answer, 520);
    if !user.is_empty() {
        parts.push(format!("User goal: {user}"));
    }
    if !answer.is_empty() {
        parts.push(format!("Outcome: {answer}"));
    }
    clip(&parts.join("\n"), SUMMARY_CHARS)
}

/// Tokenize ASCII words and CJK unigrams/bigrams identically to CodeFlow's
/// hybrid memory module.
pub fn tokenize_terms(text: &str) -> Vec<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"[A-Za-z0-9_]+|[\u{3400}-\u{9fff}]+").unwrap());

    let lower = text.to_lowercase();
    let mut terms = Vec::new();
    for m in re.find_iter(&lower) {
        let token = m.as_str();
        let is_cjk = token
            .chars()
            .all(|c| ('\u{3400}'..='\u{9fff}').contains(&c));
        if is_cjk {
            let chars: Vec<char> = token.chars().collect();
            if chars.len() == 1 {
                terms.push(format!("c1:{}", chars[0]));
            } else {
                for w in chars.windows(2) {
                    terms.push(format!("c2:{}{}", w[0], w[1]));
                }
            }
        } else {
            terms.push(format!("w:{token}"));
        }
    }
    terms
}

/// Rank documents by Okapi BM25 (`k1 = 1.2`, `b = 0.75`).
pub fn bm25_rank(documents: &[String], query: &str, top_k: usize) -> Vec<(usize, f64)> {
    let query_terms = tokenize_terms(query);
    let docs: Vec<Vec<String>> = documents.iter().map(|d| tokenize_terms(d)).collect();
    if query_terms.is_empty() || docs.is_empty() {
        return Vec::new();
    }

    let mut df: HashMap<&str, usize> = HashMap::new();
    for tokens in &docs {
        let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        for tok in unique {
            *df.entry(tok).or_insert(0) += 1;
        }
    }
    let avg_len = (docs.iter().map(Vec::len).sum::<usize>() as f64 / docs.len() as f64).max(1.0);
    let q_unique: HashSet<&str> = query_terms.iter().map(String::as_str).collect();
    let n = docs.len() as f64;

    let mut ranked = Vec::new();
    for (idx, tokens) in docs.iter().enumerate() {
        let mut tf_map: HashMap<&str, usize> = HashMap::new();
        for tok in tokens {
            *tf_map.entry(tok.as_str()).or_insert(0) += 1;
        }
        let mut score = 0.0;
        for q in &q_unique {
            let Some(&tf) = tf_map.get(q) else {
                continue;
            };
            let doc_freq = *df.get(q).unwrap_or(&0) as f64;
            let idf = (1.0 + (n - doc_freq + 0.5) / (doc_freq + 0.5)).ln();
            let tf_f = tf as f64;
            score += idf * tf_f * 2.2 / (tf_f + 1.2 * (0.25 + 0.75 * tokens.len() as f64 / avg_len));
        }
        if score > 0.0 {
            ranked.push((idx, score));
        }
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    ranked.truncate(top_k);
    ranked
}

/// Rank documents by TF-IDF cosine similarity (deterministic fallback when
/// external dense embeddings are unavailable).
pub fn tfidf_cosine_rank(documents: &[String], query: &str, top_k: usize) -> Vec<(usize, f64)> {
    let q_tokens = tokenize_terms(query);
    let docs: Vec<Vec<String>> = documents.iter().map(|d| tokenize_terms(d)).collect();
    if q_tokens.is_empty() || docs.is_empty() {
        return Vec::new();
    }

    let mut df: HashMap<&str, usize> = HashMap::new();
    for tokens in &docs {
        let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        for tok in unique {
            *df.entry(tok).or_insert(0) += 1;
        }
    }
    let total = docs.len() as f64;

    let build_vec = |tokens: &[String]| -> HashMap<String, f64> {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for tok in tokens {
            *counts.entry(tok.as_str()).or_insert(0) += 1;
        }
        let len = (tokens.len() as f64).max(1.0);
        counts
            .into_iter()
            .map(|(tok, cnt)| {
                let d = *df.get(tok).unwrap_or(&0) as f64;
                let w = (cnt as f64 / len) * ((1.0 + total / (1.0 + d)).ln() + 1.0);
                (tok.to_string(), w)
            })
            .collect()
    };

    let q_vec = build_vec(&q_tokens);
    let q_norm = q_vec.values().map(|v| v * v).sum::<f64>().sqrt();
    if q_norm == 0.0 {
        return Vec::new();
    }

    let mut ranked = Vec::new();
    for (idx, tokens) in docs.iter().enumerate() {
        let d_vec = build_vec(tokens);
        let d_norm = d_vec.values().map(|v| v * v).sum::<f64>().sqrt();
        if d_norm == 0.0 {
            continue;
        }
        let dot: f64 = q_vec
            .iter()
            .filter_map(|(k, v)| d_vec.get(k).map(|dv| v * dv))
            .sum();
        let sim = dot / (q_norm * d_norm);
        if sim > 0.0 {
            ranked.push((idx, sim));
        }
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    ranked.truncate(top_k);
    ranked
}

/// Rank documents using caller-provided dense embeddings (cosine similarity).
pub fn dense_cosine_rank(
    doc_embeddings: &[Option<Vec<f32>>],
    query_embedding: &[f32],
    top_k: usize,
) -> Vec<(usize, f64)> {
    let q_norm = query_embedding
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if q_norm == 0.0 {
        return Vec::new();
    }
    let mut ranked = Vec::new();
    for (idx, maybe_vec) in doc_embeddings.iter().enumerate() {
        let Some(vec) = maybe_vec else {
            continue;
        };
        if vec.len() != query_embedding.len() {
            continue;
        }
        let d_norm = vec
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        if d_norm == 0.0 {
            continue;
        }
        let dot: f64 = query_embedding
            .iter()
            .zip(vec.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let sim = dot / (q_norm * d_norm);
        if sim > 0.0 {
            ranked.push((idx, sim));
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    ranked.truncate(top_k);
    ranked
}

/// Fuse semantic/vector and BM25 ranked lists via Reciprocal Rank Fusion.
pub fn rrf_fuse(
    summaries: &[TurnSummary],
    semantic_hits: &[(usize, f64)],
    bm25_hits: &[(usize, f64)],
    limit: usize,
) -> Vec<RetrievalHit> {
    let mut scores: HashMap<String, f64> = HashMap::new();
    let mut lanes: HashMap<String, BTreeMap<String, LaneScore>> = HashMap::new();
    let mut reps: HashMap<String, usize> = HashMap::new();

    for (source, hits) in [("semantic", semantic_hits), ("bm25", bm25_hits)] {
        let mut seen = HashSet::new();
        for (rank_idx, &(doc_idx, raw_score)) in hits.iter().enumerate() {
            let Some(summary) = summaries.get(doc_idx) else {
                continue;
            };
            let identity = summary
                .text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();
            if identity.is_empty() || !seen.insert(identity.clone()) {
                continue;
            }
            reps.entry(identity.clone()).or_insert(doc_idx);
            let rank = rank_idx + 1;
            *scores.entry(identity.clone()).or_insert(0.0) += 1.0 / (RRF_K + rank as f64);
            lanes.entry(identity).or_default().insert(
                source.to_string(),
                LaneScore {
                    rank,
                    score: (raw_score * 1_000_000.0).round() / 1_000_000.0,
                },
            );
        }
    }

    let mut ordered: Vec<String> = scores.keys().cloned().collect();
    ordered.sort_by(|a, b| {
        let sa = scores[a];
        let sb = scores[b];
        sb.total_cmp(&sa).then_with(|| {
            summaries[reps[b]]
                .created_at
                .cmp(&summaries[reps[a]].created_at)
        })
    });
    ordered.truncate(limit);

    ordered
        .into_iter()
        .map(|id| {
            let s = &summaries[reps[&id]];
            RetrievalHit {
                summary_id: s.summary_id.clone(),
                session_key: s.session_key.clone(),
                text: s.text.clone(),
                created_at: s.created_at.clone(),
                rrf_score: (scores[&id] * 1_000_000.0).round() / 1_000_000.0,
                lanes: lanes.remove(&id).unwrap_or_default(),
            }
        })
        .collect()
}

/// Atomic JSONL store for bounded turn summaries.
pub struct TurnSummaryStore {
    file_path: PathBuf,
}

impl TurnSummaryStore {
    pub fn new(file_path: impl Into<PathBuf>) -> Self {
        Self {
            file_path: file_path.into(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.file_path
    }

    pub fn load_all(&self) -> io::Result<Vec<TurnSummary>> {
        if !self.file_path.exists() {
            return Ok(Vec::new());
        }
        let raw = std::fs::read_to_string(&self.file_path)?;
        let mut out = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(entry) = serde_json::from_str::<TurnSummary>(trimmed) {
                out.push(entry);
            }
        }
        Ok(out)
    }

    fn save_all(&self, entries: &[TurnSummary]) -> io::Result<()> {
        let mut lines = Vec::with_capacity(entries.len());
        for entry in entries {
            lines.push(
                serde_json::to_string(entry)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
            );
        }
        let content = if lines.is_empty() {
            String::new()
        } else {
            format!("{}\n", lines.join("\n"))
        };
        atomic_write_bytes(&self.file_path, content.as_bytes())
    }

    pub fn append(
        &self,
        session_key: &str,
        text: &str,
        embedding: Option<Vec<f32>>,
    ) -> io::Result<TurnSummary> {
        let mut entries = self.load_all()?;
        let entry = TurnSummary {
            summary_id: format!("mem-{}", &Uuid::new_v4().simple().to_string()[..12]),
            session_key: session_key.to_string(),
            text: clip(text, SUMMARY_CHARS),
            created_at: Utc::now().to_rfc3339(),
            embedding,
        };
        entries.push(entry.clone());
        if entries.len() > SUMMARY_LIMIT {
            let drop_count = entries.len() - SUMMARY_LIMIT;
            entries.drain(0..drop_count);
        }
        self.save_all(&entries)?;
        Ok(entry)
    }

    /// Hybrid retrieval: BM25 Top-3 + Semantic/TF-IDF Top-3 -> RRF Top-3.
    pub fn search(
        &self,
        query: &str,
        limit: usize,
        query_embedding: Option<&[f32]>,
    ) -> io::Result<Vec<RetrievalHit>> {
        let entries = self.load_all()?;
        if entries.is_empty() || query.trim().is_empty() {
            return Ok(Vec::new());
        }
        let docs: Vec<String> = entries.iter().map(|e| e.text.clone()).collect();
        let bm25_hits = bm25_rank(&docs, query, DEFAULT_CANDIDATES_PER_LANE);

        let semantic_hits = if let Some(q_emb) = query_embedding {
            let doc_embs: Vec<Option<Vec<f32>>> =
                entries.iter().map(|e| e.embedding.clone()).collect();
            let dense = dense_cosine_rank(&doc_embs, q_emb, DEFAULT_CANDIDATES_PER_LANE);
            if dense.is_empty() {
                tfidf_cosine_rank(&docs, query, DEFAULT_CANDIDATES_PER_LANE)
            } else {
                dense
            }
        } else {
            tfidf_cosine_rank(&docs, query, DEFAULT_CANDIDATES_PER_LANE)
        };

        Ok(rrf_fuse(
            &entries,
            &semantic_hits,
            &bm25_hits,
            limit.max(1),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_ascii_and_cjk_bigrams() {
        let terms = tokenize_terms("Redis 缓存一致性 fix_bug");
        assert!(terms.contains(&"w:redis".to_string()));
        assert!(terms.contains(&"w:fix_bug".to_string()));
        assert!(terms.contains(&"c2:缓存".to_string()));
        assert!(terms.contains(&"c2:存一".to_string()));
    }

    #[test]
    fn hybrid_rrf_persists_deduplicates_and_fuses_both_lanes() {
        let dir = tempfile::tempdir().unwrap();
        let store = TurnSummaryStore::new(dir.path().join("summaries.jsonl"));

        store
            .append("s1", "Fixed scheduler head-of-line blocking with session lanes", None)
            .unwrap();
        // Duplicate text should be deduplicated by RRF.
        store
            .append("s1", "Fixed scheduler head-of-line blocking with session lanes", None)
            .unwrap();
        store
            .append("s2", "Added SHA-256 checkpoint drift guard for resume safety", None)
            .unwrap();
        store
            .append("s3", "优化上下文压缩预算与记忆召回", None)
            .unwrap();

        let hits = store.search("session lanes scheduler", 3, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].lanes.contains_key("bm25"));
        assert!(hits[0].lanes.contains_key("semantic"));
        assert!(hits[0].text.contains("head-of-line"));

        let cjk_hits = store.search("上下文压缩", 3, None).unwrap();
        assert!(!cjk_hits.is_empty());
        assert!(cjk_hits[0].text.contains("记忆召回"));
    }
}
