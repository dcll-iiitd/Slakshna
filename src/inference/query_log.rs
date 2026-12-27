//! Permanent record of this node's inference: `<data_dir>/inference_log.jsonl`.
//!
//! One JSON object per line, appended as it happens, never rewritten:
//!   {"event":"answer",   "ts", "request_id", "prompt", "text", "adapter", "timing", ...}
//!   {"event":"feedback", "ts", "request_id", "node_id", "answer_score", "trust_before", "trust_after", ...}
//!   {"event":"error",    "ts", "prompt", "error", ...}
//! System One (`/decide`) writes to the same file:
//!   {"event":"decision", "ts", "request_id", "state", "question", "options", "k", "decision", "sources", "timing", ...}
//!       `decision.members` holds every adapter's own probabilities, `sources` its node and weight (same order)
//!   {"event":"decision_feedback", "ts", "request_id", "gold", "correct", "members": [{"skill", "trust_before", "trust_after", ...}]}
//!   {"event":"decision_error",    "ts", "question", "error", ...}
//! `request_id` links a rating to its answer or decision. The file holds users' full questions and
//! answers, so it is readable by the owner only; `[inference] log_queries = false` turns it off.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const LOG_FILE: &str = "inference_log.jsonl";

pub struct QueryLog {
    path: Option<PathBuf>,
    /// Serialises writers so concurrent queries never interleave lines.
    lock: Mutex<()>,
}

impl QueryLog {
    pub fn new(data_dir: &str, enabled: bool) -> Self {
        QueryLog { path: enabled.then(|| Path::new(data_dir).join(LOG_FILE)), lock: Mutex::new(()) }
    }

    /// Append `fields` (a JSON object) as one line, stamped with the event name and time.
    /// A failure is reported but never breaks the request being logged.
    pub fn append(&self, event: &str, mut fields: serde_json::Value) {
        let Some(path) = &self.path else { return };
        fields["event"] = event.into();
        fields["ts"] = chrono::Utc::now().to_rfc3339().into();
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(e) = write_line(path, &fields) {
            tracing::warn!("⚠️ Could not write {}: {}", path.display(), e);
        }
    }
}

fn write_line(path: &Path, fields: &serde_json::Value) -> std::io::Result<()> {
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
    opts.open(path)?.write_all(format!("{fields}\n").as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn appends_one_line_per_event_and_can_be_disabled() {
        let dir = std::env::temp_dir().join(format!("slakshna-qlog-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_string_lossy().to_string();
        QueryLog::new(&d, false).append("answer", serde_json::json!({}));
        assert!(!dir.join(LOG_FILE).exists());

        QueryLog::new(&d, true).append("answer", serde_json::json!({"request_id": "r1", "prompt": "two\nlines"}));
        QueryLog::new(&d, true).append("feedback", serde_json::json!({"request_id": "r1"})); // e.g. after a restart
        let body = std::fs::read_to_string(dir.join(LOG_FILE)).unwrap();
        let rows: Vec<serde_json::Value> = body.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(rows.len(), 2);
        assert_eq!((rows[0]["event"].as_str(), rows[1]["event"].as_str()), (Some("answer"), Some("feedback")));
        assert_eq!(rows[0]["prompt"], "two\nlines");
        assert_eq!(rows[0]["request_id"], rows[1]["request_id"]);
        let _ = std::fs::remove_dir_all(dir);
    }
}
