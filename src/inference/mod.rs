//! Federated inference.
//!
//! Publish (after each round): hash → blob → signed gossip announcement.
//! Query: select from local registry → fetch by hash if not cached → verify
//! SHA-256 → attach to the local model and generate on-device through the
//! Python sidecar (Bhaskera `serve` branch + PEFT).

pub mod query_log;
pub mod selector;
pub mod trust;

use crate::config::Config;
use crate::history::{BoxError, UpdateHistory};
use crate::network::mesh::MeshNetwork;
use crate::network::Network;
use crate::registry::{AdapterMeta, AdapterRegistry};
use crate::state::State;
use query_log::QueryLog;
use selector::{select, select_top_k, SelectionContext, Strategy};
use trust::{brier_skill, InferenceTrust, TrustChange, DECISION_TRUST_FILE};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};
use tracing::{info, warn};

const WEIGHTS_FILE: &str = "adapter_model.safetensors";
const CONFIG_FILE: &str = "adapter_config.json";

/// Adapter fields that `ml_engine.py` adds to its final JSON line when
/// federated inference is enabled.
#[derive(Debug, Clone, Deserialize)]
pub struct AdapterOutput {
    pub adapter_hash: String,
    pub adapter_path: String,
    pub adapter_size: u64,
    pub adapter_config: String,
    #[serde(default)]
    pub adapter_base_model: String,
    #[serde(default)]
    pub adapter_rank: u32,
    #[serde(default)]
    pub adapter_target_modules: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct InferRequest {
    pub prompt: String,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Overrides `[inference] selection` for this query.
    #[serde(default)]
    pub selection: Option<String>,
    /// Force the adapter advertised by this node (simulation / testing).
    /// Falls through to normal selection if that node has none.
    #[serde(default)]
    pub from_node: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct AdapterInfo {
    pub node_id: String,
    pub round: u64,
    pub sha256: String,
    pub cache_hit: bool,
}

#[derive(Debug, Serialize)]
pub struct InferResponse {
    /// Pass back to `POST /infer/feedback` to score this answer. `None` when the base
    /// model answered (no adapter, so no node to credit).
    pub request_id: Option<String>,
    pub text: String,
    /// `None` when the base model answered.
    pub adapter: Option<AdapterInfo>,
    pub note: Option<String>,
}

/// `POST /infer/feedback`: how good one generated answer was.
#[derive(Debug, Deserialize)]
pub struct FeedbackRequest {
    pub request_id: String,
    /// 1 = correct / fully helpful, 0 = wrong / harmful, 0.5 = neutral.
    pub score: f64,
}

#[derive(Debug, Serialize)]
pub struct FeedbackResponse {
    pub node_id: String,
    pub round: u64,
    pub sha256: String,
    pub answer_score: f64,
    #[serde(flatten)]
    pub change: TrustChange,
}

/// `POST /decide/feedback`: the option that turned out to be correct.
#[derive(Debug, Deserialize)]
pub struct DecideFeedbackRequest {
    pub request_id: String,
    /// Index into the decision's `options`.
    pub gold: usize,
}

/// How one member adapter's distribution scored against the correct option.
#[derive(Debug, Serialize)]
pub struct MemberScore {
    pub node_id: String,
    pub round: u64,
    pub sha256: String,
    /// Probability this member gave the correct option.
    pub p_gold: f64,
    pub brier: f64,
    /// Brier skill vs guessing uniformly, in [-1, 1]; the decision-trust signal.
    pub skill: f64,
    pub trust_before: f64,
    pub trust_after: f64,
    pub n: u64,
}

#[derive(Debug, Serialize)]
pub struct DecideFeedbackResponse {
    pub gold: usize,
    pub mixed_choice: usize,
    pub correct: bool,
    pub members: Vec<MemberScore>,
}

/// A generated answer waiting for feedback: which node's adapter produced it.
struct PendingAnswer {
    node_id: String,
    round: u64,
    sha256: String,
    at: std::time::Instant,
}

/// A decision waiting for its correct option: every member's own distribution.
struct PendingDecision {
    members: Vec<(DecisionSource, Vec<f64>)>,
    n_options: usize,
    mixed_choice: usize,
    at: std::time::Instant,
}

/// Upper bound on answers / decisions remembered for feedback; oldest dropped first.
const MAX_PENDING: usize = 10_000;

fn remember<T>(map: &mut HashMap<String, T>, id: String, item: T, ttl: std::time::Duration, at: fn(&T) -> std::time::Instant) {
    if map.len() >= MAX_PENDING {
        map.retain(|_, v| at(v).elapsed() <= ttl);
    }
    while map.len() >= MAX_PENDING {
        let Some(oldest) = map.iter().min_by_key(|(_, v)| at(v)).map(|(k, _)| k.clone()) else { break };
        map.remove(&oldest);
    }
    map.insert(id, item);
}

#[derive(Serialize)]
struct SidecarRequest<'a> {
    prompt: &'a str,
    max_new_tokens: u32,
    temperature: f64,
    adapter_id: Option<&'a str>,
    adapter_dir: Option<&'a str>,
}

/// A System One query: program state plus a closed set of allowed answers.
/// The reply is a probability for every option, not generated text.
#[derive(Debug, Deserialize)]
pub struct DecideRequest {
    /// The situation, as plain text (logs, a record, a message...).
    #[serde(default)]
    pub state: String,
    pub question: String,
    /// The allowed answers: 2..=255 distinct, non-empty strings.
    pub options: Vec<String>,
    /// Overrides `[inference] decision_k` (adapters mixed).
    #[serde(default)]
    pub k: Option<usize>,
    /// Overrides `[inference] combine`.
    #[serde(default)]
    pub combine: Option<String>,
    /// Overrides `[inference] permutations` (0 = auto, 1 = no debiasing, max 8).
    #[serde(default)]
    pub permutations: Option<u32>,
    /// Overrides `[inference] calibration_temperature`.
    #[serde(default)]
    pub calibration_temperature: Option<f64>,
    /// Restrict the adapter pool to these nodes (simulation / testing).
    #[serde(default)]
    pub from_nodes: Option<Vec<String>>,
}

/// One adapter's own distribution over the options.
#[derive(Debug, Serialize, Deserialize)]
pub struct DecisionMember {
    /// The adapter's SHA-256 (its identity), as used by the sidecar.
    pub name: String,
    /// Mixing weight after renormalising over the adapters that were available.
    pub weight: f64,
    pub probabilities: Vec<f64>,
    /// Probability mass the model put on the answer labels before restricting
    /// to them; low means it was not following the answer format.
    pub format_mass: f64,
}

/// The sidecar's typed decision (see `federated_inference/system_one.py`).
#[derive(Debug, Serialize, Deserialize)]
pub struct Decision {
    pub choice: usize,
    pub label: String,
    pub probabilities: Vec<f64>,
    pub confidence: f64,
    pub margin: f64,
    pub entropy: f64,
    /// Weight share of members whose own top choice equals the mixed choice.
    pub agreement: f64,
    pub two_stage: bool,
    pub finalists: Vec<usize>,
    pub min_format_mass: f64,
    pub members: Vec<DecisionMember>,
    /// Forward passes the sidecar ran and the time they took (benchmarks).
    #[serde(default)]
    pub forward_passes: u64,
    #[serde(default)]
    pub model_ms: f64,
}

/// Where the time of one decision went (milliseconds).
#[derive(Debug, Serialize, Default)]
pub struct DecideTiming {
    pub select_ms: f64,
    pub fetch_ms: f64,
    pub sidecar_ms: f64,
    pub model_ms: f64,
    pub forward_passes: u64,
    pub total_ms: f64,
}

#[derive(Debug, Serialize, Clone)]
pub struct DecisionSource {
    pub node_id: String,
    pub round: u64,
    pub sha256: String,
    pub weight: f64,
    pub cache_hit: bool,
}

#[derive(Debug, Serialize)]
pub struct DecideResponse {
    /// Pass back to `POST /decide/feedback` with the correct option once it is known.
    /// `None` when the base model decided alone (no adapter to credit).
    pub request_id: Option<String>,
    pub decision: Decision,
    pub timing: DecideTiming,
    /// Which node's adapter each member of `decision.members` came from (same order).
    pub sources: Vec<DecisionSource>,
    pub note: Option<String>,
}

#[derive(Serialize)]
struct SidecarMember<'a> {
    id: &'a str,
    dir: &'a str,
    weight: f64,
}

#[derive(Serialize)]
struct SidecarDecideRequest<'a> {
    state: &'a str,
    question: &'a str,
    options: &'a [String],
    adapters: Vec<SidecarMember<'a>>,
    combine: &'a str,
    permutations: u32,
    calibration_temperature: f64,
}

#[derive(Deserialize)]
struct SidecarResponse {
    text: String,
}

pub struct InferenceService {
    config: Config,
    own_node_id: String,
    history: Arc<RwLock<UpdateHistory>>,
    state: Arc<RwLock<State>>,
    network: Arc<RwLock<MeshNetwork>>,
    http: reqwest::Client,
    /// Serialises downloads so two queries for the same adapter fetch it once.
    fetch_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
    sidecar: Mutex<Option<tokio::process::Child>>,
    /// Generated-answer quality per node (`/infer/feedback`). Used by `/infer` selection.
    inference_trust: Mutex<InferenceTrust>,
    /// Decision quality per node (`/decide/feedback`, Brier skill). Used by `/decide`.
    decision_trust: Mutex<InferenceTrust>,
    pending_answers: Mutex<HashMap<String, PendingAnswer>>,
    pending_decisions: Mutex<HashMap<String, PendingDecision>>,
    /// Permanent record of questions, answers, decisions and feedback.
    query_log: QueryLog,
}

impl InferenceService {
    pub fn new(
        config: Config,
        own_node_id: String,
        history: Arc<RwLock<UpdateHistory>>,
        state: Arc<RwLock<State>>,
        network: Arc<RwLock<MeshNetwork>>,
    ) -> Self {
        let dir = config.node.data_dir.clone();
        let rate = config.inference.trust_rate;
        InferenceService {
            inference_trust: Mutex::new(InferenceTrust::load(&dir, rate)),
            decision_trust: Mutex::new(InferenceTrust::load_named(&dir, DECISION_TRUST_FILE, rate)),
            pending_answers: Mutex::new(HashMap::new()),
            pending_decisions: Mutex::new(HashMap::new()),
            query_log: QueryLog::new(&dir, config.inference.log_queries),
            config,
            own_node_id,
            history,
            state,
            network,
            http: reqwest::Client::new(),
            fetch_locks: Mutex::new(HashMap::new()),
            sidecar: Mutex::new(None),
        }
    }

    fn adapters_dir(&self) -> PathBuf {
        Path::new(&self.config.node.data_dir).join("adapters")
    }

    // ------------------------------------------------------------------
    // Sidecar
    // ------------------------------------------------------------------

    /// Launch `inference_engine.py` (runs under the serve venv's python).
    pub async fn start_sidecar(&self) -> Result<(), BoxError> {
        let inf = &self.config.inference;
        let mut cmd = tokio::process::Command::new(&inf.sidecar_python);
        cmd.arg("inference_engine.py")
            .current_dir(".")
            .env("SLAKSHNA_INFER_PORT", inf.sidecar_port.to_string())
            .env("SLAKSHNA_INFER_BASE_MODEL", &inf.base_model)
            .env("SLAKSHNA_SERVE_PATH", &inf.serve_bhaskera_path)
            .kill_on_drop(true);
        if let Some(gid) = self.config.node.gpu_id {
            cmd.env("CUDA_VISIBLE_DEVICES", gid.to_string());
        }
        let child = cmd.spawn().map_err(|e| format!("failed to start inference sidecar: {e}"))?;
        *self.sidecar.lock().await = Some(child);
        info!("🧠 Inference sidecar starting on 127.0.0.1:{}", inf.sidecar_port);
        Ok(())
    }

    // ------------------------------------------------------------------
    // Step 1-2: publish our adapter
    // ------------------------------------------------------------------

    /// Register the freshly exported adapter in iroh-blobs and gossip its
    /// signed metadata. Failures are logged and never affect training.
    pub async fn publish_adapter(&self, round: u64, out: &AdapterOutput) {
        if let Err(e) = self.try_publish(round, out).await {
            warn!("⚠️ Could not publish adapter for round {}: {}", round, e);
        }
    }

    /// Publish the newest adapter already on disk that this node exported
    /// (e.g. after a restart, or if an earlier publish failed). No-op if none.
    pub async fn publish_latest_existing(&self) {
        let Ok(rd) = std::fs::read_dir(self.adapters_dir()) else { return };
        // Each round may leave two adapters on disk (aggregated and the node's own "local" one);
        // re-publish the kind this node publishes (SLAKSHNA_EXPORT_KIND, default aggregated).
        let wanted = std::env::var("SLAKSHNA_EXPORT_KIND").unwrap_or_else(|_| "aggregated".to_string());
        let mut best: Option<(u64, AdapterOutput)> = None;
        for e in rd.flatten() {
            let dir = e.path();
            let read = |f: &str| std::fs::read_to_string(dir.join(f)).ok();
            let (Some(meta), Some(cfg)) = (read("adapter_meta.json"), read(CONFIG_FILE)) else { continue };
            let Ok(m) = serde_json::from_str::<serde_json::Value>(&meta) else { continue };
            if m["node_id"].as_str() != Some(self.own_node_id.as_str()) { continue }
            if m["kind"].as_str().unwrap_or("aggregated") != wanted { continue }
            let round = m["round"].as_u64().unwrap_or(0);
            if best.as_ref().map_or(false, |(r, _)| *r >= round) { continue }
            let Some(hash) = m["adapter_model_safetensors_sha256"].as_str() else { continue };
            let Ok(size) = std::fs::metadata(dir.join(WEIGHTS_FILE)).map(|x| x.len()) else { continue };
            best = Some((round, AdapterOutput {
                adapter_hash: hash.to_string(),
                adapter_path: dir.to_string_lossy().to_string(),
                adapter_size: size,
                adapter_config: cfg,
                adapter_base_model: m["base_model"].as_str().unwrap_or("").to_string(),
                adapter_rank: m["rank"].as_u64().unwrap_or(0) as u32,
                adapter_target_modules: m["target_modules"].as_array().map(|a|
                    a.iter().filter_map(|v| v.as_str().map(String::from)).collect()).unwrap_or_default(),
            }));
        }
        if let Some((round, out)) = best {
            info!("♻️ Re-publishing newest on-disk adapter (round {})", round);
            self.publish_adapter(round, &out).await;
        }
    }

    async fn try_publish(&self, round: u64, out: &AdapterOutput) -> Result<(), BoxError> {
        let weights = Path::new(&out.adapter_path).join(WEIGHTS_FILE);

        // Independent recompute: never advertise a hash we did not verify ourselves.
        let sha256 = sha256_file(&weights).await?;
        if sha256 != out.adapter_hash {
            return Err(format!("engine hash {} != file hash {}", out.adapter_hash, sha256).into());
        }

        let (blobs, endpoint_id) = {
            let net = self.network.read().await;
            (net.blobs(), net.endpoint_id().await)
        };
        let blobs = blobs.ok_or("blob service not running")?;
        let endpoint_id = endpoint_id.ok_or("endpoint not bound")?;
        let blake3 = blobs.add_file(&weights).await?;

        let trust_score = {
            let history = self.history.read().await;
            history
                .trust_rankings(usize::MAX)
                .into_iter()
                .find(|(n, _)| n == &self.own_node_id)
                .map(|(_, t)| t)
                .unwrap_or(0.0)
        };
        let keypair = {
            let st = self.state.read().await;
            st.get_keypair().cloned().ok_or("node keypair not loaded")?
        };

        let mut meta = AdapterMeta {
            node_id: self.own_node_id.clone(),
            endpoint_id,
            pubkey: String::new(),
            round,
            sha256,
            blake3,
            size: out.adapter_size,
            base_model: out.adapter_base_model.clone(),
            rank: out.adapter_rank,
            target_modules: out.adapter_target_modules.clone(),
            adapter_config: out.adapter_config.clone(),
            trust_score,
            timestamp: chrono::Utc::now().timestamp(),
            signature: String::new(),
        };
        meta.sign(&keypair);

        info!("🧩 Publishing adapter round {} sha256 {}", round, &meta.sha256[..12]);
        self.network.read().await.announce_adapter(meta).await
    }

    // ------------------------------------------------------------------
    // Steps 3-6: answer a query
    // ------------------------------------------------------------------

    /// POST JSON to a local sidecar endpoint and decode the reply.
    async fn post_sidecar<B: Serialize, R: DeserializeOwned>(&self, path: &str, body: &B) -> Result<R, BoxError> {
        let resp = self
            .http
            .post(format!("http://127.0.0.1:{}{}", self.config.inference.sidecar_port, path))
            .json(body)
            .send()
            .await
            .map_err(|e| format!("inference sidecar unreachable: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("inference sidecar error {status}: {text}").into());
        }
        Ok(resp.json().await.map_err(|e| format!("bad sidecar reply: {e}"))?)
    }

    /// System One: a typed decision (probabilities) over a closed set of options.
    ///
    /// 3. pick the top-K adapters by this node's DECISION trust (local registry only);
    /// 4-5. fetch the missing ones by hash concurrently, verifying each SHA-256;
    /// 6. every adapter scores the options in ONE forward pass on this machine
    ///    (no generation) and the distributions are mixed with trust weights.
    /// The state, question and options never leave the node.
    pub async fn decide(&self, req: DecideRequest) -> Result<DecideResponse, BoxError> {
        let inf = &self.config.inference;
        let entry = serde_json::json!({
            "state": req.state,
            "question": req.question,
            "options": req.options,
            "k": req.k.unwrap_or(inf.decision_k),
            "combine": req.combine.as_deref().unwrap_or(&inf.combine),
            "permutations": req.permutations.unwrap_or(inf.permutations),
            "calibration_temperature": req.calibration_temperature.unwrap_or(inf.calibration_temperature),
            "from_nodes": req.from_nodes,
        });
        let result = self.make_decision(req).await;
        self.log_result("decision", "decision_error", entry, &result);
        result
    }

    /// Log a request together with its reply, or with the error it ended in.
    fn log_result<T: Serialize>(&self, ok: &str, failed: &str, mut entry: serde_json::Value, result: &Result<T, BoxError>) {
        match result {
            Ok(resp) => {
                if let (Some(e), Ok(serde_json::Value::Object(r))) = (entry.as_object_mut(), serde_json::to_value(resp)) {
                    e.extend(r);
                }
                self.query_log.append(ok, entry);
            }
            Err(e) => {
                entry["error"] = e.to_string().into();
                self.query_log.append(failed, entry);
            }
        }
    }

    async fn make_decision(&self, req: DecideRequest) -> Result<DecideResponse, BoxError> {
        let t_start = std::time::Instant::now();
        let inf = &self.config.inference;
        if req.options.len() < 2 || req.options.len() > 255 {
            return Err("options must contain between 2 and 255 entries".into());
        }
        let k = req.k.unwrap_or(inf.decision_k).clamp(1, 16);
        let combine = req.combine.clone().unwrap_or_else(|| inf.combine.clone());
        if !matches!(combine.as_str(), "prob_mean" | "logit_mean") {
            return Err(format!("unknown combine rule '{combine}'").into());
        }
        let permutations = req.permutations.unwrap_or(inf.permutations).min(8);
        let calibration_temperature = req.calibration_temperature.unwrap_or(inf.calibration_temperature);
        if !calibration_temperature.is_finite() || calibration_temperature <= 0.0 {
            return Err("calibration_temperature must be finite and positive".into());
        }

        // 3. Local registry only: no network.
        let registry = self.network.read().await.registry();
        let candidates: Vec<AdapterMeta> = {
            let reg = registry.read().await;
            reg.latest_per_node().into_iter().cloned().collect()
        };
        // Decision trust only (Brier skill from /decide/feedback); training trust and
        // generated-answer trust are deliberately not used here.
        let local_trust: HashMap<String, f64> = self.decision_trust.lock().await.scores();
        let mut refs: Vec<&AdapterMeta> = candidates.iter().collect();
        // An explicit pool is a deliberate choice (testing, collecting feedback), so it
        // bypasses min_trust; otherwise a peer below it could never be scored again.
        let mut min_trust = inf.min_trust;
        if let Some(nodes) = &req.from_nodes {
            refs.retain(|m| nodes.contains(&m.node_id) || m.node_id == self.own_node_id);
            min_trust = f64::NEG_INFINITY;
        }
        let picked: Vec<(AdapterMeta, f64)> = select_top_k(
            &refs,
            &SelectionContext {
                own_node_id: &self.own_node_id,
                local_trust: &local_trust,
                min_trust,
                base_model: &inf.base_model,
            },
            k,
            inf.weight_temperature,
        )
        .into_iter()
        .map(|(m, w)| (m.clone(), w))
        .collect();

        let select_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let t_fetch = std::time::Instant::now();
        // 4-5. Fetch + verify concurrently; slow or failing adapters are dropped.
        let deadline = std::time::Duration::from_secs(inf.fetch_timeout_secs);
        let fetched = futures::future::join_all(picked.iter().map(|(m, _)| {
            let registry = registry.clone();
            async move { tokio::time::timeout(deadline, self.ensure_adapter(m, &registry)).await }
        }))
        .await;

        let mut notes: Vec<String> = Vec::new();
        let mut ready: Vec<(AdapterMeta, f64, PathBuf, bool)> = Vec::new();
        for ((meta, w), res) in picked.into_iter().zip(fetched) {
            match res {
                Ok(Ok((dir, hit))) => ready.push((meta, w, dir, hit)),
                Ok(Err(e)) => {
                    warn!("⚠️ Adapter {} dropped from the decision: {}", &meta.sha256[..12], e);
                    notes.push(format!("{} dropped ({e})", &meta.sha256[..12]));
                }
                Err(_) => {
                    warn!("⚠️ Adapter {} timed out", &meta.sha256[..12]);
                    notes.push(format!("{} dropped (fetch timeout)", &meta.sha256[..12]));
                }
            }
        }
        let total: f64 = ready.iter().map(|(_, w, _, _)| w).sum();
        if total > 0.0 {
            for r in ready.iter_mut() {
                r.1 /= total;
            }
        }
        if ready.is_empty() {
            notes.push("no adapter available; decided with the base model".into());
        }

        let fetch_ms = t_fetch.elapsed().as_secs_f64() * 1000.0;
        // 6. Local single-pass scoring.
        let dirs: Vec<String> = ready.iter().map(|(_, _, d, _)| d.to_string_lossy().to_string()).collect();
        let body = SidecarDecideRequest {
            state: &req.state,
            question: &req.question,
            options: &req.options,
            adapters: ready
                .iter()
                .zip(&dirs)
                .map(|((m, w, _, _), d)| SidecarMember { id: &m.sha256, dir: d, weight: *w })
                .collect(),
            combine: &combine,
            permutations,
            calibration_temperature,
        };
        let t_side = std::time::Instant::now();
        let decision: Decision = self.post_sidecar("/decide", &body).await?;
        let sidecar_ms = t_side.elapsed().as_secs_f64() * 1000.0;
        if decision.min_format_mass < 0.5 {
            notes.push(format!(
                "a model put only {:.0}% of its probability on the answer labels; treat the probabilities with care",
                decision.min_format_mass * 100.0
            ));
        }

        let timing = DecideTiming {
            select_ms,
            fetch_ms,
            sidecar_ms,
            model_ms: decision.model_ms,
            forward_passes: decision.forward_passes,
            total_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        };
        let sources: Vec<DecisionSource> = ready
            .into_iter()
            .map(|(m, w, _, hit)| DecisionSource {
                node_id: m.node_id,
                round: m.round,
                sha256: m.sha256,
                weight: w,
                cache_hit: hit,
            })
            .collect();

        // Remember each member's own distribution, matched to its node by adapter hash,
        // so the correct option can later be scored against every member.
        let members: Vec<(DecisionSource, Vec<f64>)> = decision
            .members
            .iter()
            .filter_map(|mem| {
                let src = sources.iter().find(|s| s.sha256 == mem.name)?;
                Some((src.clone(), mem.probabilities.clone()))
            })
            .collect();
        let request_id = if members.is_empty() {
            None
        } else {
            let id = uuid::Uuid::new_v4().to_string();
            let ttl = std::time::Duration::from_secs(inf.feedback_ttl_secs);
            let pending = PendingDecision {
                members,
                n_options: req.options.len(),
                mixed_choice: decision.choice,
                at: std::time::Instant::now(),
            };
            remember(&mut *self.pending_decisions.lock().await, id.clone(), pending, ttl, |p| p.at);
            Some(id)
        };

        Ok(DecideResponse {
            request_id,
            decision,
            timing,
            sources,
            note: if notes.is_empty() { None } else { Some(notes.join("; ")) },
        })
    }

    /// `POST /decide/feedback`: once the correct option is known, score every member
    /// adapter of that decision and update its node's decision trust. Once per decision.
    pub async fn decide_feedback(&self, req: DecideFeedbackRequest) -> Result<DecideFeedbackResponse, BoxError> {
        let ttl = std::time::Duration::from_secs(self.config.inference.feedback_ttl_secs);
        let pending = {
            const UNKNOWN: &str = "unknown request_id, or feedback was already given for it";
            let mut all = self.pending_decisions.lock().await;
            // Checked before the decision is taken out: a mistyped index must not use up its feedback.
            let n = all.get(&req.request_id).ok_or(UNKNOWN)?.n_options;
            if req.gold >= n {
                return Err(format!("gold must be an option index below {n}").into());
            }
            all.remove(&req.request_id).ok_or(UNKNOWN)?
        };
        if pending.at.elapsed() > ttl {
            return Err("feedback window for this decision has expired".into());
        }
        let mut trust = self.decision_trust.lock().await;
        let mut members = Vec::new();
        for (src, probs) in &pending.members {
            let Some((brier, skill)) = brier_skill(probs, req.gold) else { continue };
            let change = trust.record_signal(&src.node_id, skill);
            members.push(MemberScore {
                node_id: src.node_id.clone(),
                round: src.round,
                sha256: src.sha256.clone(),
                p_gold: probs[req.gold],
                brier,
                skill,
                trust_before: change.trust_before,
                trust_after: change.trust_after,
                n: change.n,
            });
        }
        if let Err(e) = trust.save() {
            warn!("⚠️ Could not save decision trust: {}", e);
        }
        drop(trust);
        info!(
            "📝 Decision feedback (gold {}): {}",
            req.gold,
            members
                .iter()
                .map(|m| format!("{} skill {:+.2} trust {:.3}->{:.3}", m.node_id, m.skill, m.trust_before, m.trust_after))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let resp = DecideFeedbackResponse {
            gold: req.gold,
            mixed_choice: pending.mixed_choice,
            correct: pending.mixed_choice == req.gold,
            members,
        };
        let mut entry = serde_json::to_value(&resp)?;
        entry["request_id"] = req.request_id.into();
        self.query_log.append("decision_feedback", entry);
        Ok(resp)
    }

    /// `POST /infer/feedback`: credit one generated answer's score to the node whose
    /// adapter produced it. Once per answer, within `feedback_ttl_secs`.
    pub async fn infer_feedback(&self, req: FeedbackRequest) -> Result<FeedbackResponse, BoxError> {
        if !req.score.is_finite() || !(0.0..=1.0).contains(&req.score) {
            return Err("score must be between 0 and 1".into());
        }
        let ttl = std::time::Duration::from_secs(self.config.inference.feedback_ttl_secs);
        let answer = self
            .pending_answers
            .lock()
            .await
            .remove(&req.request_id)
            .ok_or("unknown request_id, or feedback was already given for it")?;
        if answer.at.elapsed() > ttl {
            return Err("feedback window for this answer has expired".into());
        }
        let change = {
            let mut trust = self.inference_trust.lock().await;
            let change = trust.record(&answer.node_id, req.score);
            if let Err(e) = trust.save() {
                warn!("⚠️ Could not save inference trust: {}", e);
            }
            change
        };
        info!(
            "📝 Answer feedback {:.2} for {}: inference trust {:.3} -> {:.3}",
            req.score, answer.node_id, change.trust_before, change.trust_after
        );
        let resp = FeedbackResponse {
            node_id: answer.node_id,
            round: answer.round,
            sha256: answer.sha256,
            answer_score: req.score,
            change,
        };
        let mut entry = serde_json::to_value(&resp)?;
        entry["request_id"] = req.request_id.into();
        self.query_log.append("feedback", entry);
        Ok(resp)
    }

    pub async fn infer(&self, req: InferRequest) -> Result<InferResponse, BoxError> {
        let entry = serde_json::json!({
            "prompt": req.prompt,
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "selection": req.selection.as_deref().unwrap_or(&self.config.inference.selection),
            "from_node": req.from_node,
        });
        let result = self.answer(req).await;
        self.log_result("answer", "error", entry, &result);
        result
    }

    async fn answer(&self, req: InferRequest) -> Result<InferResponse, BoxError> {
        let strategy: Strategy = req
            .selection
            .as_deref()
            .unwrap_or(&self.config.inference.selection)
            .parse()?;

        // 3. Select from the local registry; no network involved.
        let (candidates, registry): (Vec<AdapterMeta>, Arc<RwLock<AdapterRegistry>>) = {
            let registry = self.network.read().await.registry();
            let reg = registry.read().await;
            (reg.latest_per_node().into_iter().cloned().collect(), registry.clone())
        };
        // Generated-answer trust only (feedback from /infer/feedback).
        let local_trust: HashMap<String, f64> = self.inference_trust.lock().await.scores();
        let mut refs: Vec<&AdapterMeta> = candidates.iter().collect();
        // An explicit from_node bypasses min_trust (see decide()).
        let mut min_trust = self.config.inference.min_trust;
        if let Some(n) = req.from_node.as_deref() {
            if refs.iter().any(|m| m.node_id == n) {
                refs.retain(|m| m.node_id == n);
                min_trust = f64::NEG_INFINITY;
            } else {
                warn!("from_node {} has no adapter in the registry; using normal selection", n);
            }
        }
        let chosen = select(
            &refs,
            strategy,
            &SelectionContext {
                own_node_id: &self.own_node_id,
                local_trust: &local_trust,
                min_trust,
                base_model: &self.config.inference.base_model,
            },
        )
        .cloned();

        // 4-5. Fetch (if needed) and verify. Any failure degrades to the base model.
        let mut note = None;
        let mut used: Option<(AdapterMeta, PathBuf, bool)> = None;
        match chosen {
            Some(meta) => match self.ensure_adapter(&meta, &registry).await {
                Ok((dir, hit)) => used = Some((meta, dir, hit)),
                Err(e) => {
                    warn!("⚠️ Adapter {} unavailable: {}", &meta.sha256[..12], e);
                    note = Some(format!("adapter unavailable ({e}); answered with the base model"));
                }
            },
            None => note = Some("no suitable adapter in the registry; answered with the base model".into()),
        }

        // 6. Local forward pass.
        let adapter_id = used.as_ref().map(|(m, _, _)| m.sha256.clone());
        let adapter_dir = used.as_ref().map(|(_, d, _)| d.to_string_lossy().to_string());
        let body = SidecarRequest {
            prompt: &req.prompt,
            max_new_tokens: req.max_tokens.unwrap_or(256),
            temperature: req.temperature.unwrap_or(0.7),
            adapter_id: adapter_id.as_deref(),
            adapter_dir: adapter_dir.as_deref(),
        };
        let resp = self
            .http
            .post(format!("http://127.0.0.1:{}/generate", self.config.inference.sidecar_port))
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("inference sidecar unreachable: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("inference sidecar error {status}: {text}").into());
        }
        let parsed: SidecarResponse = resp.json().await.map_err(|e| format!("bad sidecar reply: {e}"))?;

        let request_id = match &used {
            Some((m, _, _)) => {
                let id = uuid::Uuid::new_v4().to_string();
                let ttl = std::time::Duration::from_secs(self.config.inference.feedback_ttl_secs);
                let pending = PendingAnswer {
                    node_id: m.node_id.clone(),
                    round: m.round,
                    sha256: m.sha256.clone(),
                    at: std::time::Instant::now(),
                };
                remember(&mut *self.pending_answers.lock().await, id.clone(), pending, ttl, |p| p.at);
                Some(id)
            }
            None => None,
        };
        Ok(InferResponse {
            request_id,
            text: parsed.text,
            adapter: used.map(|(m, _, hit)| AdapterInfo {
                node_id: m.node_id,
                round: m.round,
                sha256: m.sha256,
                cache_hit: hit,
            }),
            note,
        })
    }

    /// Return the local directory of `meta`'s adapter, downloading it by hash
    /// from the nodes that hold it if it is not cached. The bool is true on a cache hit.
    /// A cached copy must still match the advertised hash; one that does not is
    /// downloaded again.
    async fn ensure_adapter(
        &self,
        meta: &AdapterMeta,
        registry: &Arc<RwLock<AdapterRegistry>>,
    ) -> Result<(PathBuf, bool), BoxError> {
        let final_dir = self.adapters_dir().join(&meta.sha256);
        if self.cached_copy_ok(meta, &final_dir).await {
            touch(&final_dir);
            return Ok((final_dir, true));
        }

        let hash_lock = {
            let mut locks = self.fetch_locks.lock().await;
            locks.entry(meta.sha256.clone()).or_default().clone()
        };
        let _guard = hash_lock.lock().await;
        // Another query may have finished the download while we waited.
        if self.cached_copy_ok(meta, &final_dir).await {
            return Ok((final_dir, true));
        }
        if final_dir.join(WEIGHTS_FILE).is_file() {
            warn!("🚫 Cached adapter {} does not match its advertised hash or config; fetching it again", &meta.sha256[..12]);
        }

        if meta.size > self.config.inference.max_adapter_bytes {
            return Err(format!("adapter is {} bytes, over the configured limit", meta.size).into());
        }
        let blobs = self.network.read().await.blobs().ok_or("blob service not running")?;

        // The advertiser first, then any other node advertising the same hash.
        let mut sources: Vec<AdapterMeta> = vec![meta.clone()];
        {
            let reg = registry.read().await;
            for h in reg.holders_of(&meta.sha256) {
                if !sources.iter().any(|s| s.node_id == h.node_id) {
                    sources.push(h.clone());
                }
            }
        }

        let adapters_dir = self.adapters_dir();
        std::fs::create_dir_all(&adapters_dir)?;
        let tmp_dir = adapters_dir.join(format!(".fetch_{}", meta.sha256));
        let mut last_err: BoxError = "no sources".into();

        for src in &sources {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            std::fs::create_dir_all(&tmp_dir)?;
            let tmp_weights = tmp_dir.join(WEIGHTS_FILE);

            info!("⬇️ Fetching adapter {} from {}", &meta.sha256[..12], src.node_id);
            if let Err(e) = blobs.fetch(&src.blake3, &src.endpoint_id, &tmp_weights).await {
                warn!("⚠️ Fetch from {} failed: {}", src.node_id, e);
                last_err = e;
                continue;
            }

            // 5. Verify against the advertised hash before the file is ever used.
            let actual = sha256_file(&tmp_weights).await?;
            if actual != meta.sha256 {
                warn!(
                    "🚫 Hash mismatch from {}: advertised {} got {}",
                    src.node_id, &meta.sha256[..12], &actual[..12]
                );
                registry.write().await.mark_rejected(&src.node_id, &meta.sha256);
                last_err = format!("hash mismatch from {}", src.node_id).into();
                continue;
            }

            std::fs::write(tmp_dir.join(CONFIG_FILE), &meta.adapter_config)?;
            // Our own export carries metadata that marks it as ours after a restart: keep it.
            let own_meta = final_dir.join("adapter_meta.json");
            if own_meta.is_file() {
                std::fs::copy(&own_meta, tmp_dir.join("adapter_meta.json"))?;
            }
            let _ = std::fs::remove_dir_all(&final_dir); // clear any partial or damaged copy
            std::fs::rename(&tmp_dir, &final_dir)?;
            info!("✅ Adapter {} verified and cached", &meta.sha256[..12]);
            self.evict_cache(registry).await;
            return Ok((final_dir, false));
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
        Err(last_err)
    }

    /// Whether `dir` holds exactly the adapter `meta` advertises.
    async fn cached_copy_ok(&self, meta: &AdapterMeta, dir: &Path) -> bool {
        // The config is signed too: a changed alpha or rank changes the answers as much as the weights.
        same_json_file(&dir.join(CONFIG_FILE), &meta.adapter_config)
            && matches!(sha256_file(&dir.join(WEIGHTS_FILE)).await, Ok(h) if h == meta.sha256)
    }

    /// Keep at most `cache_max_adapters` fetched adapters; our own are never evicted.
    async fn evict_cache(&self, registry: &Arc<RwLock<AdapterRegistry>>) {
        let own_hashes: Vec<String> = {
            let reg = registry.read().await;
            reg.latest_per_node()
                .into_iter()
                .filter(|m| m.node_id == self.own_node_id)
                .map(|m| m.sha256.clone())
                .collect()
        };
        let Ok(rd) = std::fs::read_dir(self.adapters_dir()) else { return };
        let mut entries: Vec<(std::time::SystemTime, PathBuf)> = rd
            .flatten()
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                !name.starts_with('.') && !own_hashes.contains(&name)
            })
            .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
            .collect();
        entries.sort_by_key(|(t, _)| *t);
        let excess = entries.len().saturating_sub(self.config.inference.cache_max_adapters);
        for (_, path) in entries.into_iter().take(excess) {
            info!("🧹 Evicting cached adapter {}", path.display());
            let _ = std::fs::remove_dir_all(path);
        }
    }

    /// Registry contents for `GET /adapters`.
    pub async fn list_adapters(&self) -> Vec<serde_json::Value> {
        let registry = self.network.read().await.registry();
        let reg = registry.read().await;
        let training_trust: HashMap<String, f64> = {
            let history = self.history.read().await;
            history.trust_rankings(usize::MAX).into_iter().collect()
        };
        let inference = self.inference_trust.lock().await;
        let decision = self.decision_trust.lock().await;
        reg.latest_per_node()
            .into_iter()
            .map(|m| {
                serde_json::json!({
                    "node_id": m.node_id,
                    "round": m.round,
                    "sha256": m.sha256,
                    "size": m.size,
                    "base_model": m.base_model,
                    "rank": m.rank,
                    "advertised_trust": m.trust_score,
                    // Three independent trusts; each capability uses only its own.
                    "training_trust": training_trust.get(&m.node_id).copied().unwrap_or(0.0),
                    "inference_trust": inference.get(&m.node_id).map(|t| t.score).unwrap_or(0.0),
                    "inference_feedback": inference.get(&m.node_id).map(|t| t.n).unwrap_or(0),
                    "decision_trust": decision.get(&m.node_id).map(|t| t.score).unwrap_or(0.0),
                    "decision_feedback": decision.get(&m.node_id).map(|t| t.n).unwrap_or(0),
                    "cached": self.adapters_dir().join(&m.sha256).join(WEIGHTS_FILE).is_file(),
                    "is_self": m.node_id == self.own_node_id,
                })
            })
            .collect()
    }
}

/// Bump a directory's mtime so LRU eviction sees it as recently used.
fn touch(dir: &Path) {
    let _ = std::fs::File::open(dir).and_then(|f| f.set_modified(std::time::SystemTime::now()));
}

/// Same JSON content, whatever the formatting (a node's own export is indented).
fn same_json_file(path: &Path, expected: &str) -> bool {
    let parse = |s: &str| serde_json::from_str::<serde_json::Value>(s).ok();
    let found = std::fs::read_to_string(path).ok().and_then(|s| parse(&s));
    found.is_some() && found == parse(expected)
}

async fn sha256_file(path: &Path) -> Result<String, BoxError> {
    let path = path.to_path_buf();
    tokio::task::spawn_blocking(move || -> Result<String, BoxError> {
        let mut f = std::fs::File::open(&path)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1024 * 1024];
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(hex::encode(hasher.finalize()))
    })
    .await?
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shape `system_one.Decision.to_dict()` produces must deserialize.
    #[test]
    fn decision_matches_the_python_sidecar_shape() {
        let json = r#"{
            "choice": 1, "label": "free disk space",
            "probabilities": [0.1, 0.7, 0.15, 0.05],
            "confidence": 0.7, "margin": 0.55, "entropy": 0.9, "agreement": 1.0,
            "two_stage": false, "finalists": [], "min_format_mass": 0.98,
            "members": [{"name": "abc", "weight": 1.0,
                         "probabilities": [0.1, 0.7, 0.15, 0.05], "format_mass": 0.98}]
        }"#;
        let d: Decision = serde_json::from_str(json).expect("sidecar JSON must parse");
        assert_eq!(d.choice, 1);
        assert_eq!(d.members.len(), 1);
        assert!((d.probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    #[test]
    fn decide_request_needs_only_question_and_options() {
        let r: DecideRequest = serde_json::from_str(r#"{"question":"q","options":["a","b"]}"#).unwrap();
        assert_eq!(r.state, "");
        assert!(r.k.is_none() && r.permutations.is_none() && r.from_nodes.is_none());
        assert!(serde_json::from_str::<DecideRequest>(r#"{"options":["a","b"]}"#).is_err());
    }
}
