//! Inference trust: how good each node's adapter has been at answering queries.
//!
//! Evidence is answer feedback only (`POST /infer/feedback`), credited to the node
//! whose adapter produced the answer. This is independent of training trust (the
//! signed peer reviews in `history.rs`): it never reads or writes them, and training
//! never reads this.
//!
//! Each feedback carries an answer score in [0, 1] (1 = correct / fully helpful,
//! 0 = wrong / harmful, 0.5 = neutral). It becomes a signal in [-1, 1]:
//!
//! ```text
//! signal = 2 * answer_score - 1
//! score  = (1 - rate) * score + rate * signal      (starts at 0: no evidence)
//! ```
//!
//! So trust rises only when the adapter's answers helped, falls when they did not,
//! stays put with no feedback, and recent answers count more than old ones.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const TRUST_FILE: &str = "inference_trust.json";

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct NodeInferenceTrust {
    /// Recency-weighted answer quality in [-1, 1]; 0 = no evidence.
    pub score: f64,
    /// Feedback received for this node's adapters.
    pub n: u64,
    /// Plain average answer score in [0, 1], for reporting.
    pub mean_answer: f64,
}

/// Outcome of one feedback, returned to the caller.
#[derive(Debug, Clone, Serialize)]
pub struct TrustChange {
    pub signal: f64,
    pub trust_before: f64,
    pub trust_after: f64,
    pub n: u64,
}

pub struct InferenceTrust {
    path: Option<PathBuf>,
    rate: f64,
    nodes: HashMap<String, NodeInferenceTrust>,
}

/// Answer score in [0, 1] to a signal in [-1, 1].
pub fn signal(answer_score: f64) -> f64 {
    (2.0 * answer_score - 1.0).clamp(-1.0, 1.0)
}

fn clamp_rate(rate: f64) -> f64 {
    if rate.is_finite() { rate.clamp(0.0, 1.0) } else { 0.2 }
}

impl InferenceTrust {
    /// In-memory store (tests).
    pub fn new(rate: f64) -> Self {
        InferenceTrust { path: None, rate: clamp_rate(rate), nodes: HashMap::new() }
    }

    /// Load from `<data_dir>/inference_trust.json`. A missing or unreadable file
    /// starts empty (every node neutral) rather than failing the node.
    pub fn load(data_dir: &str, rate: f64) -> Self {
        let path = Path::new(data_dir).join(TRUST_FILE);
        let nodes = std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str::<HashMap<String, NodeInferenceTrust>>(&s).ok())
            .unwrap_or_default();
        InferenceTrust { path: Some(path), rate: clamp_rate(rate), nodes }
    }

    /// Credit one answer to `node_id`. The caller validates `answer_score` in [0, 1].
    pub fn record(&mut self, node_id: &str, answer_score: f64) -> TrustChange {
        let s = signal(answer_score);
        let rate = self.rate;
        let entry = self.nodes.entry(node_id.to_string()).or_default();
        let before = entry.score;
        entry.score = ((1.0 - rate) * entry.score + rate * s).clamp(-1.0, 1.0);
        entry.n += 1;
        entry.mean_answer += (answer_score - entry.mean_answer) / entry.n as f64;
        TrustChange { signal: s, trust_before: before, trust_after: entry.score, n: entry.n }
    }

    /// Score per node, for adapter selection. Nodes without feedback are absent (0).
    pub fn scores(&self) -> HashMap<String, f64> {
        self.nodes.iter().map(|(k, v)| (k.clone(), v.score)).collect()
    }

    pub fn get(&self, node_id: &str) -> Option<&NodeInferenceTrust> {
        self.nodes.get(node_id)
    }

    /// Write to disk (temp file + rename, so a crash never leaves half a file).
    pub fn save(&self) -> std::io::Result<()> {
        let Some(path) = &self.path else { return Ok(()) };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.tmp");
        let body = serde_json::to_string_pretty(&self.nodes)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_feedback_means_neutral() {
        let t = InferenceTrust::new(0.2);
        assert!(t.scores().is_empty());
        assert!(t.get("a").is_none());
    }

    #[test]
    fn good_answers_raise_and_bad_answers_lower_trust() {
        let mut t = InferenceTrust::new(0.2);
        for _ in 0..5 {
            t.record("good", 1.0);
            t.record("bad", 0.0);
        }
        let s = t.scores();
        assert!(s["good"] > 0.5, "good = {}", s["good"]);
        assert!(s["bad"] < -0.5, "bad = {}", s["bad"]);
    }

    #[test]
    fn neutral_answer_does_not_raise_trust() {
        let mut t = InferenceTrust::new(0.2);
        let c = t.record("a", 0.5);
        assert_eq!(c.signal, 0.0);
        assert_eq!(c.trust_after, 0.0);
    }

    #[test]
    fn recent_answers_count_more() {
        let mut t = InferenceTrust::new(0.2);
        for _ in 0..10 {
            t.record("a", 1.0);
        }
        let high = t.scores()["a"];
        for _ in 0..3 {
            t.record("a", 0.0);
        }
        assert!(t.scores()["a"] < high);
    }

    #[test]
    fn score_stays_in_range_and_mean_is_tracked() {
        let mut t = InferenceTrust::new(1.0);
        t.record("a", 1.0);
        t.record("a", 0.0);
        let e = t.get("a").unwrap();
        assert!((-1.0..=1.0).contains(&e.score));
        assert_eq!(e.n, 2);
        assert!((e.mean_answer - 0.5).abs() < 1e-12);
    }

    #[test]
    fn survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("slakshna-inf-trust-{}", uuid::Uuid::new_v4()));
        let d = dir.to_string_lossy().to_string();
        let mut t = InferenceTrust::load(&d, 0.2);
        t.record("a", 1.0);
        t.save().unwrap();
        let again = InferenceTrust::load(&d, 0.2);
        assert_eq!(again.get("a"), t.get("a"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
