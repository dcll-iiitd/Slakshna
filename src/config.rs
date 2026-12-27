use serde::{Deserialize, Serialize};
use std::fs;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub federation: FederationConfig,
    #[serde(default)]
    pub training: TrainingConfig,
    #[serde(default)]
    pub compression: CompressionConfig,
    pub node: NodeConfig,
    pub network: NetworkConfig,
    #[serde(default)]
    pub discovery: DiscoveryConfig,
    #[serde(default)]
    pub inference: InferenceConfig,
    pub logging: LoggingConfig,
}

/// Federated inference. Disabled by default so training-only configs keep
/// working unchanged.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Adapter selection strategy: "trust" (highest inference trust, i.e. best
    /// answer feedback so far),
    /// "self" (this node's own personalised adapter) or "latest" (newest round).
    #[serde(default = "default_selection")]
    pub selection: String,
    /// Adapters from nodes whose inference trust (answer feedback, in [-1, 1]) is
    /// below this are ignored. Nodes with no feedback yet have 0.
    #[serde(default)]
    pub min_trust: f64,
    /// How fast inference trust follows answer feedback (0..1): each feedback moves a
    /// node's score this fraction of the way towards the new answer's signal.
    #[serde(default = "default_trust_rate")]
    pub trust_rate: f64,
    /// How long after an answer `POST /infer/feedback` still accepts a score for it.
    #[serde(default = "default_feedback_ttl")]
    pub feedback_ttl_secs: u64,
    /// Append every question, answer and rating to `<data_dir>/inference_log.jsonl`.
    #[serde(default = "default_true")]
    pub log_queries: bool,
    /// How many fetched adapters are kept on disk (own adapters are never evicted).
    #[serde(default = "default_cache_max_adapters")]
    pub cache_max_adapters: usize,
    /// Refuse to fetch adapters larger than this.
    #[serde(default = "default_max_adapter_bytes")]
    pub max_adapter_bytes: u64,
    /// Base model the local inference sidecar loads (HF name or local path).
    /// Adapters advertising a different base model are never selected.
    #[serde(default)]
    pub base_model: String,
    /// Local port of the Python inference sidecar (Bhaskera `serve` branch).
    #[serde(default = "default_sidecar_port")]
    pub sidecar_port: u16,
    /// Path to the Bhaskera `serve` submodule checkout.
    #[serde(default = "default_serve_path")]
    pub serve_bhaskera_path: String,
    /// Python interpreter for the sidecar (the serve venv's python).
    #[serde(default = "default_sidecar_python")]
    pub sidecar_python: String,
    /// Spawn the sidecar automatically. Disable to run it yourself.
    #[serde(default = "default_true")]
    pub spawn_sidecar: bool,
    /// Skip the federated training loop: the node only gossips, serves
    /// adapters and answers queries. For testing inference on saved adapters.
    #[serde(default)]
    pub serve_only: bool,
    /// Max time to wait for a missing adapter before trying the next candidate.
    #[serde(default = "default_fetch_timeout")]
    pub fetch_timeout_secs: u64,
    /// Max time to wait for the local sidecar to answer.
    #[serde(default = "default_request_timeout")]
    pub request_timeout_secs: u64,
    /// Hard cap on tokens generated per query, whatever the caller asks for.
    #[serde(default = "default_max_new_tokens_limit")]
    pub max_new_tokens_limit: u32,
    /// Longest accepted prompt, in characters.
    #[serde(default = "default_max_prompt_chars")]
    pub max_prompt_chars: usize,
    /// Format prompts with the model's chat template (the adapters were trained on
    /// chat-formatted data). Without it a chat model tends to continue the prompt
    /// instead of answering it. A request can opt out with `"raw": true`.
    #[serde(default = "default_true")]
    pub chat_template: bool,
    /// If set, `POST /infer` requires `Authorization: Bearer <token>`. The API
    /// listens on `network.host`, which is usually 0.0.0.0, and each query costs GPU time.
    #[serde(default)]
    pub api_token: Option<String>,
}

fn default_fetch_timeout() -> u64 { 30 }
fn default_trust_rate() -> f64 { 0.2 }
fn default_feedback_ttl() -> u64 { 24 * 3600 }
fn default_request_timeout() -> u64 { 300 }
fn default_max_new_tokens_limit() -> u32 { 1024 }
fn default_max_prompt_chars() -> usize { 32 * 1024 }
fn default_selection() -> String { "trust".to_string() }
fn default_cache_max_adapters() -> usize { 16 }
fn default_max_adapter_bytes() -> u64 { 2 * 1024 * 1024 * 1024 }
fn default_sidecar_port() -> u16 { 8765 }
fn default_serve_path() -> String { "Bhaskera-serve".to_string() }
fn default_sidecar_python() -> String { "python".to_string() }

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            selection: default_selection(),
            min_trust: 0.0,
            trust_rate: default_trust_rate(),
            feedback_ttl_secs: default_feedback_ttl(),
            log_queries: true,
            cache_max_adapters: default_cache_max_adapters(),
            max_adapter_bytes: default_max_adapter_bytes(),
            base_model: String::new(),
            sidecar_port: default_sidecar_port(),
            serve_bhaskera_path: default_serve_path(),
            sidecar_python: default_sidecar_python(),
            spawn_sidecar: true,
            serve_only: false,
            fetch_timeout_secs: default_fetch_timeout(),
            request_timeout_secs: default_request_timeout(),
            max_new_tokens_limit: default_max_new_tokens_limit(),
            max_prompt_chars: default_max_prompt_chars(),
            chat_template: true,
            api_token: None,
        }
    }
}

/// Identifies the federation a node participates in. Every node sharing an `id`
/// derives the same gossip topic and therefore trains together.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FederationConfig {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    /// Length of a federated epoch. Nodes align to this on the wall clock so
    /// that independently started peers land on the same boundary.
    #[serde(default = "default_epoch_duration")]
    pub epoch_duration_secs: u64,
    /// How far into the epoch a node waits for peer updates to arrive before
    /// aggregating with whatever it has.
    #[serde(default = "default_sync_deadline")]
    pub sync_deadline_secs: u64,
    /// Number of participants expected in the federation. Once updates from
    /// this many nodes are on record, the sync barrier is released early.
    #[serde(default = "default_expected_peers")]
    pub expected_peers: usize,
}

fn default_epoch_duration() -> u64 {
    600
}
fn default_sync_deadline() -> u64 {
    300
}
fn default_expected_peers() -> usize {
    6
}

impl Default for TrainingConfig {
    fn default() -> Self {
        TrainingConfig {
            epoch_duration_secs: default_epoch_duration(),
            sync_deadline_secs: default_sync_deadline(),
            expected_peers: default_expected_peers(),
        }
    }
}

/// Settings for model-delta transport.  The payload itself remains opaque to
/// the Rust gossip layer; these values are passed to the Python ML engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionConfig {
    #[serde(default = "default_compression_enabled")]
    pub enabled: bool,
    #[serde(default = "default_sparsity")]
    pub sparsity: f64,
    #[serde(default = "default_quantization")]
    pub quantization: String,
    #[serde(default)]
    pub allow_legacy_delta_format: bool,
    #[serde(default = "default_max_payload_bytes")]
    pub max_payload_bytes: usize,
    #[serde(default = "default_max_tensor_elements")]
    pub max_tensor_elements: usize,
}

fn default_compression_enabled() -> bool { true }
fn default_sparsity() -> f64 { 0.1 }
fn default_quantization() -> String { "symmetric_int8".to_string() }
// Base64 expands by roughly 4/3; retain room under gossip's 10 MiB message cap.
fn default_max_payload_bytes() -> usize { 7 * 1024 * 1024 }
fn default_max_tensor_elements() -> usize { 10_000_000 }

impl Default for CompressionConfig {
    fn default() -> Self {
        Self {
            enabled: default_compression_enabled(),
            sparsity: default_sparsity(),
            quantization: default_quantization(),
            allow_legacy_delta_format: false,
            max_payload_bytes: default_max_payload_bytes(),
            max_tensor_elements: default_max_tensor_elements(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    pub id: String,
    pub data_dir: String,
    #[serde(default)]
    pub gpu_id: Option<u32>,
    #[serde(default)]
    pub num_gpus: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NetworkConfig {
    pub host: String,
    pub p2p_port: u16,
    pub ws_port: u16,
    pub api_port: u16,
    /// Optional seed peers, as Iroh EndpointId strings, each optionally suffixed
    /// with `@host:port` to pin a direct address on closed networks.
    ///
    /// Every entry is an equal member of the federation — there is no privileged
    /// node here. The list may be empty: a node that finds no seeds still starts,
    /// advertises itself over mDNS and the mainline DHT, and merges into the swarm
    /// as soon as any peer shows up. Peers learned at runtime are remembered in
    /// `{data_dir}/rocksdb` and redialled automatically on the next start.
    #[serde(default, alias = "boot_nodes")]
    pub peers: Option<Vec<String>>,
    /// Optional list of allowed Iroh EndpointId strings.
    /// If non-empty, only these peers may connect (whitelisting).
    #[serde(default)]
    pub allowed_peers: Option<Vec<String>>,
    /// Reject model updates and peer reviews that are not signed by the key
    /// behind their `node_id`. Turn off only while migrating a federation whose
    /// nodes still run builds that send placeholder signatures.
    #[serde(default = "default_true")]
    pub require_signed_records: bool,
}

/// Which serverless discovery mechanisms this node participates in. All of them
/// are symmetric: a node both advertises itself and looks others up.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveryConfig {
    /// mDNS on the local network. Zero-config discovery of federation members on
    /// the same LAN or the same host, scoped to the federation id.
    #[serde(default = "default_true")]
    pub mdns: bool,
    /// BitTorrent mainline DHT. Resolves an EndpointId to its current address
    /// anywhere on the internet without contacting any server we operate.
    #[serde(default = "default_true")]
    pub dht: bool,
    /// Number 0's public pkarr/DNS address lookup. Fastest resolution path, but
    /// it is third-party infrastructure — turn it off for a fully self-contained
    /// federation and rely on `mdns` + `dht`.
    #[serde(default = "default_true")]
    pub dns: bool,
    /// Use public relay servers as a fallback transport when direct hole punching
    /// fails. Relays only forward encrypted QUIC; they cannot read traffic.
    #[serde(default = "default_true")]
    pub relay: bool,
}

fn default_true() -> bool {
    true
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        DiscoveryConfig { mdns: true, dht: true, dns: true, relay: true }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoggingConfig {
    pub level: String,
}

impl Config {
    pub fn load(path: &str) -> Result<Self, BoxError> {
        let content = fs::read_to_string(path)?;
        let config: Config = toml::from_str(&content)?;
        if !config.compression.sparsity.is_finite()
            || config.compression.sparsity <= 0.0
            || config.compression.sparsity > 1.0
        {
            return Err("compression.sparsity must be finite and in (0, 1]".into());
        }
        if config.compression.quantization != "symmetric_int8" {
            return Err("compression.quantization must be symmetric_int8".into());
        }
        if config.compression.max_payload_bytes == 0
            || config.compression.max_payload_bytes > 2000000000
        {
            return Err("compression.max_payload_bytes must be between 1 and 2000000000".into());
        }
        if config.compression.max_tensor_elements == 0 {
            return Err("compression.max_tensor_elements must be positive".into());
        }
        if !matches!(config.inference.selection.as_str(), "trust" | "self" | "latest") {
            return Err("inference.selection must be one of: trust, self, latest".into());
        }
        if config.inference.max_new_tokens_limit == 0 {
            return Err("inference.max_new_tokens_limit must be positive".into());
        }
        if config.inference.api_token.as_deref().map_or(false, |t| t.is_empty()) {
            return Err("inference.api_token must not be empty (remove it to disable the check)".into());
        }
        if config.inference.enabled && config.inference.base_model.is_empty() {
            return Err("inference.base_model must be set when inference.enabled = true".into());
        }
        Ok(config)
    }

    pub fn save(&self, path: &str) -> Result<(), BoxError> {
        let content = toml::to_string_pretty(self)?;
        fs::write(path, content)?;
        Ok(())
    }
}
