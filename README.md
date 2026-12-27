<div align="center">

<img src="assets/banner.svg" alt="SLAKSHNA — Decentralized Geo-Localised Personalized Federated Learning" width="100%"/>

<br/>

[![License](https://img.shields.io/badge/License-Apache_2.0-6366f1?style=flat-square)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-f74c00?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Ray_Train-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Iroh](https://img.shields.io/badge/Iroh-v1.0.2_·_QUIC-22d3ee?style=flat-square)](https://www.iroh.computer/)
[![Stars](https://img.shields.io/github/stars/dcll-iiitd/Slakshna?style=flat-square&color=a78bfa)](https://github.com/dcll-iiitd/Slakshna/stargazers)


**[Overview](#-overview) · [Features](#-key-features) · [Architecture](#-architecture) · [Quick start](#-quick-start) · [Configuration](#-configuration) · [Geo-distributed](#-running-across-geo-localised-machines) · [API](#-http--websocket-api) · [Results](#-results) · [Contributing](#-contributing)**

</div>

<br/>

> **SLAKSHNA** is a peer-to-peer federated-learning framework written in **Rust**, paired with **Bhaskera**, a Python engine for distributed LoRA training.
> Nodes train locally, gossip compressed model deltas to one another, and weight what they receive by **trust**. There is no central aggregator, no bootstrap node and no synchronous round to wait on, so it works for institutions and HPC clusters behind firewalls.

<img src="assets/divider.svg" alt="" width="100%"/>

## 🌐 Overview

Classic federated learning needs a server everyone can reach, and a round barrier that moves at the speed of the slowest participant. Research groups, hospitals and universities usually have neither: their machines sit behind campus firewalls, on SLURM clusters, in different cities.

SLAKSHNA drops both assumptions.

| | Classic federated learning | **SLAKSHNA** |
| :-- | :-- | :-- |
| **Coordination** | Central aggregation server | None: every node is identical |
| **Rounds** | Synchronous, blocked by stragglers | Asynchronous, continuous training |
| **Aggregation** | Plain averaging | Trust-weighted, scored by cosine similarity and validation loss |
| **Reachability** | Needs an open, reachable server | NAT traversal, relays, DHT discovery, optional tunnels |
| **Bandwidth** | Dense weights | Sparse, int8-quantized deltas |
| **Privacy** | Varies | Clipping, Gaussian noise, optional Opacus |

<img src="assets/divider.svg" alt="" width="100%"/>

## ✨ Key Features

<table>
<tr>
<td width="50%" valign="top">

**🔁 Asynchronous P2P training**

Nodes train continuously on local data, broadcast compressed deltas and evaluate their peers as updates arrive. Nobody waits for stragglers.

</td>
<td width="50%" valign="top">

**🕸️ Iroh QUIC mesh and gossip**

Built on **Iroh v1.0.2**: QUIC transport, direct NAT traversal and `iroh-gossip` topic swarms. Peers are identified by Ed25519 `EndpointId` public keys.

</td>
</tr>
<tr>
<td valign="top">

**🚫 No bootstrap node**

Membership comes from the shared `[federation] id` alone. Nodes find each other through **mDNS**, the **BitTorrent mainline DHT**, **pkarr/DNS** and **gossip peer exchange**. Each node also remembers every peer it has met in its own RocksDB, so a restarted federation reassembles itself.

</td>
<td valign="top">

**🧱 Firewall and VPN traversal**

For strict campus or corporate networks, SLAKSHNA supports static public tunnels through **[Playit.gg](https://playit.gg)**. That gives a node a fixed public address with no root access and no router configuration.

</td>
</tr>
<tr>
<td valign="top">

**🛡️ Trust-weighted aggregation**

Before it is used, each incoming update is scored by its cosine similarity to the node's own update **plus** how much it lowers the loss on held-out rows the node never trains on. The peer's trust score (`alpha`, normalized to `w_i`) moves with that signal and sets how much of its update is used, so harmful peers lose weight round by round. Settings: `federated.trust_beta`, `loss_weight` and `heldout_rows` in `node_template.yaml`. (Re-ranker training uses cosine similarity only.)

</td>
<td valign="top">

**📦 Sparse, quantized deltas**

Deltas are top-k sparsified, symmetrically quantized to **int8**, then base64-encoded. At 1% sparsity that is roughly 98% less traffic than dense fp32 (see [wire format](docs/delta_wire_format.md)).

</td>
</tr>
<tr>
<td valign="top">

**🔒 Differential privacy**

L2 clipping and Gaussian noise protect local gradients against membership-inference and model-inversion attacks. Optional integration with **Opacus** (`PrivacyEngine`) and `opt-einsum`.

</td>
<td valign="top">

**🖥️ HPC and SLURM ready**

Works with `srun` / `sbatch`. SLURM-allocated GPUs map cleanly, with no port collisions. Ray Train drives distributed GPU/CPU training, and LoRA keeps the deltas small.

</td>
</tr>
</table>

<img src="assets/divider.svg" alt="" width="100%"/>

## 🧩 Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        Axum HTTP & WS Server                           │
│                     (Node Status, Leaderboard)                         │
├──────────────────────────────────┬─────────────────────────────────────┤
│         Rust P2P Engine          │           Python ML Engine          │
│                                  │                                     │
│  • Iroh Mesh & Gossip Protocol   │  • ml_engine.py Bridge              │
│  • Decentralized Sync            │  • Bhaskera (Ray Train / PyTorch)   │
│  • Local State Persistence       │  • LoRA Fine-Tuning & SparseLoCo    │
│  • Asynchronous Evaluation       │  • Differential Privacy             │
├──────────────────────────────────┴─────────────────────────────────────┤
│                    Iroh Network (`iroh-gossip`)                        │
│          (QUIC / Ed25519 TLS 1.3 / mDNS / STUN / Playit.gg)            │
└────────────────────────────────────────────────────────────────────────┘
```

### Life of a model update

```mermaid
flowchart LR
    A["Local training<br/>LoRA via Bhaskera"] --> B["Clip + noise<br/>differential privacy"]
    B --> C["Top-k sparsify<br/>int8 quantize"]
    C --> D(("Gossip<br/>over Iroh QUIC"))
    D --> E["Peer scores update<br/>cosine similarity<br/>validation loss"]
    E --> F["Trust alpha updated<br/>weight w_i"]
    F --> G["Trust-weighted<br/>aggregation"]
    G --> A
```

### Security model

| Layer | Protection |
| :-- | :-- |
| **Transport** | Every node generates an Ed25519 keypair at startup (`src/network/mesh.rs`). All traffic across the mesh is wrapped in **TLS 1.3 over QUIC**, whether it goes direct, via a relay or through a tunnel. |
| **Tunnels** | Services such as Playit.gg only forward packets. They hold no private keys, so they cannot read or alter model weights. |
| **Poisoning** | `ml_engine.py` checks each delta against local validation metrics. An erratic or hostile peer's `alpha` drops and its weight in the average goes to about `0.0`. |
| **Privacy** | Sparsification and quantization combined with differential privacy make it impractical to reconstruct raw samples (chat data, patient records and so on) from the shared deltas. |
| **Input validation** | Receivers validate the delta schema, sizes, indices and scales *before* allocating dense tensors (see [wire format](docs/delta_wire_format.md)). |

### Technology stack

| Layer | Technologies |
| :-- | :-- |
| **Networking core** | **Rust** (edition 2021), **Tokio** |
| **P2P** | **Iroh** (`iroh`, `iroh-gossip`, `iroh-relay`), **QUIC**, **Ed25519 / TLS 1.3**, **Playit.gg** tunnels |
| **Discovery** | **mDNS** (`iroh-mdns-address-lookup`), **mainline DHT** (`iroh-mainline-address-lookup`), **pkarr/DNS**, gossip peer exchange, on-disk peer cache |
| **API** | **Axum 0.7**, **Hyper**, **tokio-tungstenite**, **Serde** |
| **ML engine** | **Python 3.11+**, **PyTorch**, **Ray / Ray Train** (`TorchTrainer`) |
| **Transformers and PEFT** | **Hugging Face Transformers**, **PEFT (LoRA)**, **PyArrow** (Parquet caching), **PyYAML** |
| **Privacy** | Gradient clipping, Gaussian noise, **Opacus**, **opt-einsum** |

<img src="assets/divider.svg" alt="" width="100%"/>

## 🚀 Quick start

### Prerequisites

- **Rust** and Cargo (stable toolchain)
- **Python 3.11+**
- A GPU for real training runs. Plain CPU is enough to build and explore.

### 1. Clone with the submodule

```bash
git clone --recursive https://github.com/dcll-iiitd/Slakshna.git
cd Slakshna
```

### 2. Install and build

```bash
# Set up the Bhaskera ML engine (installs Python dependencies)
cd Bhaskera
bash setup.sh
source bhaskera-activate.sh
cd ..

# Set up SLAKSHNA itself, then build the Rust node
bash setup.sh
cargo build --release
```

<details>
<summary><b>Rust or Python installed in a custom location?</b> (scratch drives, shared clusters)</summary>

<br/>

Export your paths before compiling or running:

```bash
# 1. Point to your Rust & Cargo installation
export CARGO_HOME=/mnt/disk1/slakshna/rust/.cargo
export RUSTUP_HOME=/mnt/disk1/slakshna/rust/.rustup
export PATH=$CARGO_HOME/bin:$PATH

# 2. Activate the Python environment (uv, poetry, venv ...)
if [ -f "/mnt/disk1/slakshna/Bhaskera/bhaskera-activate.sh" ]; then
    source /mnt/disk1/slakshna/Bhaskera/bhaskera-activate.sh
elif [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi
```

</details>

### 3. Launch a local multi-node cluster

Ready-made 2-, 4- and 6-node setups live in [`examples/`](examples).

```bash
./start_cluster.sh 4          # start 4 nodes in the background (2, 4 or 6)
tail -f logs/node1_cluster.log  # follow a node's log
curl localhost:8545/status    # ask a node how it is doing
./stop_cluster.sh             # shut everything down
```

The nodes find each other over mDNS, so there is nothing to wire up by hand. To run a single node with an explicit config:

```bash
./target/release/iiitd --config node1.toml
```

### 4. Prepare data and tune the model

Tokenize your data first (see [Dataset tokenization](#dataset-tokenization)), then adjust [`node_template.yaml`](node_template.yaml) to pick your model and training mode.

<img src="assets/divider.svg" alt="" width="100%"/>

## 🔧 Configuration

Two files control a node. The **`.toml`** file configures the Rust node (federation, network, discovery, compression). The **`node_template.yaml`** file configures the Python ML engine.

### Node configuration (`.toml`)

Every node file has the same shape. There is **no bootstrap node and no node type**. Membership is decided by the shared `[federation] id`.

```toml
[federation]
id = "slakshna-fl-1"        # Nodes sharing this id derive the same gossip topic and train together
name = "SLAKSHNA Federation"

[training]
epoch_duration_secs = 600   # Length of one federated epoch (aligned to the wall clock)
sync_deadline_secs = 300    # How far into the epoch to wait for peer updates before aggregating
expected_peers = 6          # Release the sync barrier early once this many nodes have reported

[compression]
enabled = true
sparsity = 0.1              # Fraction of delta entries kept (top-k), in (0, 1]
quantization = "symmetric_int8"
max_payload_bytes = 7340032 # 7 MiB raw; ~9.3 MiB once base64-encoded, under gossip's 10 MiB cap

[node]
id = "node-1"
data_dir = "./data-node1"   # Delta storage and node identity. Do not delete it
gpu_id = 0                  # GPU assigned to this node for local training

[network]
host = "0.0.0.0"
p2p_port = 9000             # Iroh QUIC router
api_port = 8545             # Axum HTTP REST API
ws_port = 8546              # WebSocket stream
peers = []                  # Optional seeds; empty is fine

[discovery]
mdns = true                 # Zero-config discovery on the local network
dht = true                  # Serverless global lookup over the BitTorrent mainline DHT
dns = true                  # Number 0's public pkarr/DNS lookup
relay = true                # Public relays as a fallback when hole punching fails

[logging]
level = "info"
```

> [!IMPORTANT]
> Every node in a federation must share the same `[federation] id`. It is hashed into the 32-byte gossip topic **and** the mDNS service label, so a mismatch silently puts nodes into different swarms. All nodes should also use the same compression settings.

<details>
<summary><b>How much does compression save?</b></summary>

<br/>

A kept entry costs about 5 bytes on the wire (int8 value plus int32 index), against 4 bytes per entry for a dense fp32 tensor. Base64 adds a third on top. These are estimates from the [wire format](docs/delta_wire_format.md), not benchmarks:

| `sparsity` | Approx. payload vs dense fp32 | Approx. saving |
| :-- | :-- | :-- |
| `0.01` | ~1.7% | **~98%** |
| `0.1` (default) | ~17% | ~83% |

</details>

### Joining a federation

A node never depends on a particular other node being up. Start it with `peers = []` and it comes up alone, advertises itself, and merges into the swarm as soon as any member appears.

| Mechanism | Scope | Depends on |
| :-- | :-- | :-- |
| **mDNS** (`discovery.mdns`) | Same LAN or host | Nothing, multicast only |
| **Remembered peers** | Anywhere | `{data_dir}/rocksdb`. Every peer ever met is redialled on start |
| **Gossip peer exchange** | Anywhere | One reachable member; the swarm hands over the rest |
| **Mainline DHT / pkarr DNS** (`discovery.dht`, `discovery.dns`) | Internet | The public DHT. No server we operate |

On a LAN there is nothing to configure. Across the internet, hand **any** member's `EndpointId` to a joining node:

```toml
[network]
peers = ["a65a49db0894467a3b6d95eda3924c309a5589e265f734332f2b65100364be90"]
```

Each node prints its `EndpointId` at startup and serves it at `GET /status`. `GET /peers` lists live neighbours and the remembered set. The ID is derived from the keypair in `{data_dir}/rocksdb`, so it is **stable across restarts**. If no discovery mechanism can reach a peer, pin it to an address with `<EndpointId>@<host>:<port>`.

### Model and training configuration (`node_template.yaml`)

At runtime `ml_engine.py` reads `node_template.yaml`, fills in node-specific paths (`tokenized_path`, `save_directory`) and writes a `config_{node-id}.yaml` for Ray Train.

| Area | What to change |
| :-- | :-- |
| **Model** | `model.name` (for example `NousResearch/Llama-2-7b-hf`), dtypes, Liger kernels |
| **LoRA vs full tuning** | Toggle `lora.enabled`. For LoRA set `rank`, `alpha` and target modules. For full-parameter tuning, disable LoRA and use an optimizer such as `galore_muon` |
| **Optimizer** | `federated.optimizer`, `batch_size`, `learning_rate`, `gradient_accumulation_steps`, `max_steps` |
| **Distribution** | `distributed.strategy: "fsdp"`, activation checkpointing, sharding |
| **Data** | `data.dataset_name`, rendering format (for example `chatml`) |

> [!NOTE]
> Changes to `node_template.yaml` apply to every node in a local simulation unless `ml_engine.py` overrides them.

### Dataset tokenization

Raw JSONL is converted to packed Parquet shards that the trainer loads directly.

```bash
cd Bhaskera
# 1. Edit configs/tokenize_south_asia.yaml: set data.path (raw JSONL) and data.cache_dir (output)
# 2. Tokenize
bhaskera-tokenize --config configs/tokenize_south_asia.yaml
# 3. Copy the printed `tokenized_path:` into node_template.yaml under data.tokenized_path
```

<details>
<summary><b>Re-ranker (cross-encoder) training</b></summary>

<br/>

Besides causal-LM fine-tuning, SLAKSHNA and Bhaskera can train **cross-encoder re-rankers**: models that score a (query, passage) pair to re-order first-stage retrieval results. It works standalone (Bhaskera) and federated (`ml_engine.py`).

**Choosing the training type.** The only switch is the top-level `task` key. It defaults to `causal_lm`, so existing configs are unchanged.

| | Normal LLM training | Re-ranker training |
| :-- | :-- | :-- |
| `task` | omit, or `causal_lm` | `reranker` |
| `model.name` | causal LM (OLMo, Qwen, Llama ...) | sequence-classification model (for example `cross-encoder/ms-marco-MiniLM-L-6-v2`, BGE/XLM-R/BERT rerankers, or a decoder such as Qwen) |
| Data keys | `data.name`, `format`, `tokenized_path`, `train_path` | `data.train_path`, optional `data.val_path` |
| Tokenization step | yes (cached) | none, pairs are tokenized on the fly |
| Extra section | none | `reranker:` |
| `training.distributed.strategy` | `fsdp` or `ddp` | `ddp` only |
| Loss | next-token cross-entropy | listwise / pairwise / pointwise ranking loss |
| Validation metrics | loss, perplexity | MRR@k, NDCG@k, Recall@k |

All nodes in one federation must use the same `task`, model and LoRA settings, because they exchange weight deltas.

**Data format.** JSONL, a `.json` array or `.parquet`. `train_path` and `val_path` may be a file, a directory or a glob. Two row layouts are accepted and detected per row (they may be mixed in one file):

```json
{"query": "...", "positives": ["..."], "negatives": ["..."]}
{"query": "...", "passage": "...", "label": 1}
```

- Grouped rows accept the aliases `positive|pos|pos_passages` and `negative|neg|negs|hard_negatives`. Either side may be a single string, and a passage may be `{"title": "...", "text": "..."}`.
- Pointwise rows are grouped by query text. `label > reranker.positive_threshold` (default `0.5`) is positive, so graded labels (0-3) work. Aliases: `document|text` for the passage, `score|relevance` for the label.
- Queries with no positive are dropped (a warning reports how many).
- Each training group has 1 positive plus `group_size - 1` negatives. If a query has too few hard negatives, random passages from other queries fill the rest.

**Standalone**

```bash
python Bhaskera/scripts/make_reranker_sample.py --out Bhaskera/dataset/reranker_sample   # optional smoke-test data
bhaskera-train --config Bhaskera/configs/reranker.yaml --num-workers 2
```

`Bhaskera/configs/reranker.yaml` is a commented template. Checkpoints go to `checkpoint.save_dir` (`step_*/`, with `adapter_model.safetensors` holding LoRA and head when LoRA is on) plus `reranker_metrics.json` with the final validation metrics.

**Federated**

1. Copy [`examples/reranker/node_template.yaml`](examples/reranker/node_template.yaml) to each node's `node_template.yaml`.
2. Point `data.train_path` (and `val_path`) at that node's local data.
3. Start the nodes as usual. Each round trains `training.max_steps` optimizer steps, shares the sparsified, clipped LoRA and classification-head delta, and aggregates peers' deltas with trust weights, as in the LLM flow.
4. Each round's `metadata` reports the loss, plus MRR/NDCG when `val_path` is set.

Keep `training.seed` identical on all nodes: it fixes the shared head and LoRA starting point. Data position carries over between rounds (`--resume-samples`, `--resume-epoch`), and a full pass over the data reshuffles it.

**`reranker:` options**

| Key | Default | Meaning |
| :-- | :-- | :-- |
| `loss` | `listwise` | `listwise` (softmax CE over the group), `pairwise` (RankNet), `pointwise` (BCE) |
| `group_size` | `8` | Passages per query per step (1 positive plus negatives), at least 2 |
| `max_length` | `512` | Max tokens per (query, passage) pair |
| `temperature` | `1.0` | Divides scores before the loss |
| `positive_threshold` | `0.5` | Pointwise rows: `label >` this is positive |
| `eval_ks` | `[1, 10]` | k values for MRR/NDCG/Recall |
| `eval_max_queries` | `1000` | Validation queries scored per evaluation |
| `eval_max_candidates` | `100` | Candidates scored per validation query (positives are never dropped) |
| `eval_batch_size` | `64` | Pairs per forward pass at evaluation |
| `eval_at_end` | `true` | Always evaluate when the run or round ends (needs `val_path`) |

`lora.enabled: false` switches to full fine-tuning (use `lr` around `2e-5` instead of `2e-4`). `evaluation.enabled: true` adds periodic validation every `evaluation.validation.every_n_steps` / `every_n_epochs`. `training.batch_size` counts queries per GPU, so each micro-step scores `batch_size x group_size` pairs.

**Notes and limits**

- DDP only: no FSDP or QLoRA for re-rankers (a non-DDP `strategy` is ignored with a warning).
- If the base checkpoint's head has a different number of labels (for example a 2-label cross-encoder), the head is re-initialised to one score, identically on every node.
- LoRA targets every Linear layer except the head by default (`target_modules: ["auto"]`). The head is always trained and exported with the LoRA weights.

**Troubleshooting**

- `row N matches neither layout`: a row lacks `positives`/`negatives` or `passage` + `label`.
- `Not enough queries ... for world_size x batch_size`: lower `training.batch_size` or the GPU count, or add data.
- `None of the N resume tensors matched`: the node's model or LoRA settings differ from the ones that produced `<id>_base_lora.pth`. Delete that file or align the settings.
- Loss spikes from batch to batch are normal with small batches. Judge progress by validation MRR/NDCG.

</details>

<img src="assets/divider.svg" alt="" width="100%"/>

## 🌍 Running across geo-localised machines

Try it **without a tunnel first**. Relays plus DHT/pkarr lookup traverse most NATs on their own, and no node needs a public address. The steps below are the fallback for machines behind strict university or corporate firewalls (NAT or deep packet inspection) that block hole punching and relay traffic outright.

> [!NOTE]
> The tunnelled node is **not** a bootstrap node. It is an ordinary member that happens to have a reachable address. Once a joining node is in the swarm it learns every other member through gossip.

[Playit.gg](https://playit.gg) creates an outbound tunnel from your machine to a public server and gives your node a static public address. Because Iroh encrypts end to end, the tunnel only ever carries ciphertext.

#### Step 1: start the tunnel (main machine, e.g. Delhi)

Do this **before** starting the SLAKSHNA node.

1. Install `playit`.
2. Start the daemon, for example `cd ~/playit && ./playit start`.
3. Follow the prompt to create a **UDP/TCP tunnel** pointing at your Iroh `p2p_port` (for example `9000`).
4. Playit assigns a public endpoint. **Note the IP and port**, for example `147.185.221.225:42060`.

#### Step 2: start the tunnelled node (main machine)

```bash
./target/release/iiitd --config node1.toml
```

The node prints its `EndpointId`, which is stable across restarts:

```text
INFO 🔑 Iroh EndpointId: a65a49db0894467a3b6d95eda3924c309a5589e265f734332f2b65100364be90
INFO 🤝 Any peer can join this federation with: peers = ["a65a49db…64be90"]
```

#### Step 3: connect the other nodes (e.g. Mumbai)

In the other machine's config (for example `node2.toml`), combine the `EndpointId` from step 2 with the Playit address from step 1 as `<EndpointId>@<playit_ip>:<playit_port>`. This pins the address and bypasses discovery:

```toml
[network]
peers = ["a65a49db0894467a3b6d95eda3924c309a5589e265f734332f2b65100364be90@147.185.221.225:42060"]
```

```bash
./target/release/iiitd --config node2.toml
```

The joining node dials the public address, authenticates against the `EndpointId`, and joins. Gossip then introduces it to every other member. The peers it meets are cached in its own `data_dir`, so on the next start it no longer needs that entry.

### Academic SLURM clusters

1. **Never run on a login node without a GPU allocation.** `torch.cuda.is_available()` will fail with `no GPUs found!`.
2. **Set `gpu_id = 0`** in your `.toml`. SLURM maps the allocated card to `CUDA_VISIBLE_DEVICES=0` inside the job.
3. **Launch with `srun` on the GPU partition:**

```bash
srun -p gpu --gres=gpu:1 --time=04:00:00 ./target/release/iiitd --config node1.toml
```

<img src="assets/divider.svg" alt="" width="100%"/>

## 📡 HTTP & WebSocket API

Every node exposes an Axum API for monitoring status and trust evaluations (default ports: HTTP `8545`, WebSocket `8546`).

| Method | Endpoint | Description |
| :-- | :-- | :-- |
| `GET` | `/status` | Federation id, completed round, active P2P peer count, node status and `EndpointId` |
| `GET` | `/peers` | Live neighbours and the remembered peer set |
| `GET` | `/updates` | Every model update and peer review on record |
| `GET` | `/updates/latest` | The most recent record in the local update history |
| `GET` | `/updates/:index` | What each participant contributed at that position in its log |
| `GET` | `/leaderboard` | Trust-score rankings (`alpha` / `w_i`) |
| `WS` | `ws://localhost:8546/ws` | Live stream of peer-evaluation updates |

```bash
curl -s localhost:8545/leaderboard
```

<img src="assets/divider.svg" alt="" width="100%"/>

## 🧪 Testing model poisoning

Simulate a malicious node by setting the `MALICIOUS_NODES` environment variable:

```bash
MALICIOUS_NODES="node-2" ./target/release/iiitd --config node2.toml
```

In malicious mode `node-2` trains with a destructive learning rate (`learning_rate = 1.0`). A delta that is too large or contains NaN/Inf is rejected outright and costs `node-2` the maximum trust penalty; any other delta is scored by cosine similarity and held-out loss, and its weight falls if it is harmful. Every node logs the evidence per peer and round (`⚖️ …: cosine …, held-out loss drop …, weight …`), and `/leaderboard` shows the resulting trust.

## 📈 Results

Plots are generated by the scripts in [`plots_script/`](plots_script) from runs in `logs/` and `results/`.

<div align="center">

<img src="results/detailed_federated_training_dashboard.png" alt="Training loss, merge boundaries, learning-rate resets and perplexity across federated rounds" width="92%"/>

<sub><b>Federated training dashboard.</b> Loss falls across rounds while the learning rate resets at each merge boundary, and post-merge perplexity drops from roughly 35 to under 5.</sub>

<br/><br/>

<img src="results/ml_convergence.png" alt="Convergence of honest nodes versus a malicious poisoner" width="92%"/>

<sub><b>Poisoning defence.</b> Honest nodes converge. The malicious node (<code>node-2</code>) stays flat because its updates are down-weighted.</sub>

</div>

<img src="assets/divider.svg" alt="" width="100%"/>

## 📁 Repository structure

```text
Slakshna/
├── src/                      Rust node
│   ├── main.rs               entry point, federated epoch loop, P2P orchestrator
│   ├── network/              Iroh QUIC + gossip (mesh.rs, mod.rs): discovery and sync
│   ├── api.rs                Axum REST endpoints and WebSocket broadcast
│   ├── config.rs             TOML loader (federation, training, network, compression)
│   ├── history.rs            append-only per-peer log of updates and reviews
│   └── identity.rs           Ed25519 keypair and stable NodeId
├── ml_engine.py              Python bridge: LoRA training, DP clipping, peer evaluation
├── federated_communication/  aggregation, privacy, quantization, sparsification
├── Bhaskera/                 distributed LLM training framework (git submodule)
├── node_template.yaml        base training config (HF / Ray / PEFT)
├── node1.toml … node5.toml   sample node configs
├── examples/                 ready-made 2 / 4 / 6-node clusters and a re-ranker template
├── evaluations/              checkpoint to LoRA-adapter conversion and GOQA evaluation
├── scripts/                  benchmark and sweep drivers
├── plots_script/             plotting for loss, trust scores, latency and accuracy
├── results/                  generated plots
├── logs/                     runtime logs and epoch-loss CSVs
├── docs/                     wire-format spec, contributor guidelines
├── tests/                    transport tests
├── setup.sh                  dependency install and build
└── start_cluster.sh · stop_cluster.sh
```

### Further reading

| Document | What's inside |
| :-- | :-- |
| [`docs/delta_wire_format.md`](docs/delta_wire_format.md) | Sparse quantized delta format (v1) and its validation rules |
| [`docs/AGENTS.md`](docs/AGENTS.md) | Contributor guidelines: layout, commands, style, PRs |
| [`evaluations/README.md`](evaluations/README.md) | Converting checkpoints to PEFT adapters and evaluating on GlobalOpinionQA |

<img src="assets/divider.svg" alt="" width="100%"/>

## 🤝 Contributing

Contributions are welcome. Before opening a PR, run:

```bash
cargo fmt --check && cargo check && cargo test
```

Use short conventional-commit prefixes (`feat:`, `fix:`, `docs:`, `refactor:`). Describe the behaviour change, list how you verified it, and flag any config or wire-format impact. Never commit secrets, node key material, checkpoints or large logs. See [`docs/AGENTS.md`](docs/AGENTS.md) for details.

<details>
<summary><b>Working with the Bhaskera submodule</b></summary>

<br/>

`Bhaskera` is a Git submodule, so update both the parent repo and the submodule.

**Pull updates**

```bash
git pull
git submodule update --init --recursive   # or: git pull --recurse-submodules
```

**Changing files outside Bhaskera** (Rust code, configs, README) is the usual workflow:

```bash
git add . && git commit -m "Update README" && git push
```

**Changing files inside Bhaskera** needs two pushes: first the submodule, then the parent, which records the new submodule commit.

```bash
# 1. Push the code (inside Bhaskera, branch "Slakshna")
cd Bhaskera
git add . && git commit -m "Fixed bug" && git push origin Slakshna

# 2. Bookmark it in the parent
cd ..
git add Bhaskera && git commit -m "Update Bhaskera to latest commit" && git push
```

> [!WARNING]
> **Never push the parent before the child.** If the parent points at a Bhaskera commit that isn't on GitHub yet, teammates get `fatal: not our ref`.

**Switching to a branch where `Bhaskera` isn't a submodule yet** can make Git refuse to checkout. Move the folder aside temporarily:

```bash
mv Bhaskera Bhaskera_backup
git checkout main
git submodule update --init --recursive
rm -rf Bhaskera_backup
```

</details>

## 📄 License

Released under the **[Apache License 2.0](LICENSE)**.

<br/>

<div align="center">

Built with Rust, Iroh and PyTorch by [**dcll-iiitd**](https://github.com/dcll-iiitd)

<sub>⭐ If SLAKSHNA is useful to you, a star helps others find it.</sub>

</div>

<img src="assets/footer.svg" alt="" width="100%"/>