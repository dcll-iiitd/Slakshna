import sys
import json
import os
import hashlib
import socket

try:
    import setproctitle
    setproctitle.setproctitle("BhaskeraMLEngine")
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["HF_HOME"] = os.path.join(BASE_DIR, "hf_cache")
os.environ["XDG_CACHE_HOME"] = os.path.join(BASE_DIR, "cache")


if len(sys.argv) > 1 and sys.argv[1] != "--help":
    my_id_arg = sys.argv[1]
    short_id = my_id_arg[-6:] if len(my_id_arg) > 6 else my_id_arg
    # With SLAKSHNA_TMP_BASE set, drop the "sl_t_" prefix: Ray's unix-socket paths cap at 107 bytes.
    node_tmp = os.path.join(os.environ.get("SLAKSHNA_TMP_BASE", "/tmp"),
                            short_id if os.environ.get("SLAKSHNA_TMP_BASE") else f"sl_t_{short_id}")
    os.makedirs(node_tmp, exist_ok=True)
    os.environ["RAY_TMPDIR"] = node_tmp
    os.environ["TMPDIR"] = node_tmp

    # Force ALL Ray internal ports to be unique for this specific node
    port_offset = int(hashlib.md5(my_id_arg.encode()).hexdigest()[:8], 16) % 1000
    os.environ["RAY_PORT"] = str(6379 + port_offset)
    os.environ["RAY_CLIENT_SERVER_PORT"] = str(10001 + port_offset)
    os.environ["RAY_RAYLET_PORT"] = str(12000 + port_offset)
    os.environ["RAY_NODE_MANAGER_PORT"] = str(13000 + port_offset)
    os.environ["RAY_OBJECT_MANAGER_PORT"] = str(14000 + port_offset)
else:
    _shared_tmp = os.path.join(os.environ.get("SLAKSHNA_TMP_BASE", "/tmp"), "sl_t_shared")
    os.makedirs(_shared_tmp, exist_ok=True)
    os.environ["RAY_TMPDIR"] = _shared_tmp
    os.environ["TMPDIR"] = _shared_tmp

import torch
import numpy as np
import csv
from datetime import datetime
import subprocess
import yaml
import base64
import io
import math
from federated_communication import trust, tokenized_cache  # peer trust; tokenized-dataset check

# CONFIGURATION
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "ml_models")
STATE_DIR = os.path.join(BASE_DIR, "ml_states")
DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_DIR = os.path.join(BASE_DIR, "logs")

TRUST_CSV = os.path.join(LOG_DIR, "trust_scores_new.csv")
MALICIOUS_LOG = os.path.join(LOG_DIR, "malicious_nodes.txt")
ACCURACY_CSV = os.path.join(LOG_DIR, "accuracy_scores.csv")
RUNTIME_LOG = os.path.join(LOG_DIR, "runtime_comm.log")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(STATE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

from federated_communication import (
    COMPRESSION_ENABLED,
    DELTA_SPARSITY,
    DELTA_QUANTIZATION,
    DELTA_FORMAT,
    DELTA_VERSION,
    encode_delta_envelope,
    decode_delta_envelope,
    sparsify_tensor,
    apply_differential_privacy_and_clipping,
    validate_peer_delta,
    aggregate_deltas
)


def get_device(my_id):
    """
    Map each node to a dedicated GPU.
    """
    if not torch.cuda.is_available():
        print(f"[{my_id}] WARNING: CUDA not available – running on CPU", file=sys.stderr)
        return torch.device("cpu")

    num_gpus = torch.cuda.device_count()

    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        gpu_idx = 0
    else:
        gpu_idx = int(hashlib.md5(my_id.encode()).hexdigest()[:8], 16) % num_gpus

    device = torch.device(f"cuda:{gpu_idx}")
    torch.cuda.set_device(device)
    torch.cuda.empty_cache()
    print(
        f"[{my_id}] 🔥 Using GPU {gpu_idx}: {torch.cuda.get_device_name(gpu_idx)} | "
        f"Memory: {torch.cuda.get_device_properties(gpu_idx).total_memory / 1e9:.1f} GB",
        file=sys.stderr,
    )
    return device


def log_trust_scores(my_id, weights):
    file_exists = os.path.isfile(TRUST_CSV)
    with open(TRUST_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "observer_node", "peer_node", "weight"])
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for peer_id, weight in weights.items():
            writer.writerow([timestamp, my_id, peer_id, weight])



def prepare_bhaskera_config(my_id, is_malicious, training_mode="finetuning", state=None):
    with open(os.path.join(BASE_DIR, "node_template.yaml"), "r") as f:
        config = yaml.safe_load(f)

    node_data_dir = os.path.join(DATA_DIR, f"data_{my_id}")

    # Experiments: each node trains on its own (non-IID) slice. SLAKSHNA_PARTITION_ROOT/<node>/ holds
    # train.jsonl and tokenized/, where <node> is the basename of the node's data_dir minus "data-"
    # (data-node1 -> node1). Unset = every node shares data.tokenized_path from node_template.yaml.
    partition_root = os.environ.get("SLAKSHNA_PARTITION_ROOT")
    if partition_root:
        part = os.path.basename(os.environ.get("IIITD_DATA_DIR", "").rstrip("/")).replace("data-", "", 1)
        part_dir = os.path.join(partition_root, part)
        if not part or not os.path.isdir(part_dir):
            raise SystemExit(f"SLAKSHNA_PARTITION_ROOT={partition_root} has no partition {part!r} for this node")
        config.setdefault("data", {})["train_path"] = os.path.join(part_dir, "train.jsonl")
        config["data"]["tokenized_path"] = os.path.join(part_dir, "tokenized")
    
    if config.get("data", {}).get("tokenized_path") and config["data"]["tokenized_path"] != "dummy":
        node_cache_dir = config["data"]["tokenized_path"]
    else:
        node_cache_dir = os.path.join(node_data_dir, "tokenized_cache")
        
    node_ckpt_dir = os.path.join(MODEL_DIR, f"ckpt_{my_id}")
    os.makedirs(node_data_dir, exist_ok=True)
    os.makedirs(node_ckpt_dir, exist_ok=True)

    config["data"]["tokenized_path"] = node_cache_dir
    config["data"]["cache_dir"] = node_cache_dir  # Required by Bhaskera tokenizer
    
    # Aggressively override all possible checkpoint keys to prevent nodes from colliding in a hardcoded directory
    if "checkpoint" not in config: config["checkpoint"] = {}
    if "training" not in config: config["training"] = {}
    config["checkpoint"]["save_dir"] = node_ckpt_dir
    config["checkpoint"]["save_directory"] = node_ckpt_dir
    config["checkpoint"]["checkpoint_dir"] = node_ckpt_dir
    config["checkpoint"]["enabled"] = True
    config["checkpoint"]["save_interval"] = config["checkpoint"].get("local_interval", 1)
    config["training"]["output_dir"] = node_ckpt_dir
    config["output_dir"] = node_ckpt_dir
    
    # Ensure the ML Engine initializes training from the aggregated base weights of the previous epoch
    if "lora" not in config: config["lora"] = {}
    config["lora"]["resume_path"] = os.path.join(MODEL_DIR, f"{my_id}_base_lora.pth")
    
    # Translate learning_rate to lr for Bhaskera if present in YAML
    if "learning_rate" in config["training"]:
        config["training"]["lr"] = config["training"]["learning_rate"]

    # Prevent port collisions when multiple nodes run on the same machine
    if "monitoring" not in config:
        config["monitoring"] = {}
    
    port_offset = int(hashlib.md5(my_id.encode()).hexdigest()[:8], 16) % 1000
    config["monitoring"]["dashboard_port"] = 8265 + port_offset
    config["monitoring"]["metrics_export_port"] = 9265 + port_offset

    if is_malicious:
        # Poisoning the model with huge LR
        config["training"]["lr"] = 1.0

    opt_name = config.get("federated", {}).get("optimizer", "adamw").lower()

    if opt_name == "muon":
        config.setdefault("plugins", {})["optimizers"] = ["bhaskera.plugins.optimizers.muon"]
        config.setdefault("training", {})["optimizer"] = {
            "backend": "plugin",
            "name": "muon",
            "kwargs": {
                "optim_bits": 8
            }
        }
    elif opt_name == "galore":
        config.setdefault("plugins", {})["optimizers"] = ["bhaskera.plugins.optimizers.galore"]
        config.setdefault("training", {})["optimizer"] = {
            "backend": "plugin",
            "name": "galore",
            "kwargs": {
                "rank": 128,
                "update_proj_gap": 200,
                "scale": 0.25,
                "proj_type": "std"
            }
        }
    elif opt_name == "galore_muon":
        config.setdefault("plugins", {})["optimizers"] = ["bhaskera.plugins.optimizers.galore_muon"]
        user_kwargs = config.get("training", {}).get("optimizer", {}).get("kwargs", {})
        config.setdefault("training", {})["optimizer"] = {
            "backend": "plugin",
            "name": "galore_muon",
            "kwargs": user_kwargs
        }

    if training_mode == "pretraining":
        config.setdefault("lora", {})["enabled"] = False
        # Point to local directory containing the aggregated base model
        local_model_dir = os.path.join(MODEL_DIR, f"{my_id}_base_full")
        if os.path.exists(local_model_dir):
            config.setdefault("model", {})["name"] = local_model_dir

    config_path = os.path.join(BASE_DIR, f"config_{my_id}.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    return config_path, node_cache_dir, node_ckpt_dir


def flatten_tensors(delta_dict):
    tensors = []
    for k in sorted(delta_dict.keys()):
        if torch.is_tensor(delta_dict[k]):
            tensors.append(delta_dict[k].flatten())
    if not tensors:
        return torch.tensor([])
    return torch.cat(tensors)

def log_runtime(my_id, event, **kwargs):
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "node_id": my_id,
        "host_name": socket.gethostname(),
        "event": event,
        **kwargs,
    }
    file_exists = os.path.isfile(RUNTIME_LOG)
    with open(RUNTIME_LOG, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

def get_adapter_path(ckpt_dir):
    # Use os.walk to recursively find the safetensors or bin file 
    # to handle hardcoded output paths like checkpoints/run/...
    latest_time = 0
    best_path = None
    
    for root, _, files in os.walk(ckpt_dir):
        for f in files:
            # if f in ["adapter_model.safetensors", "adapter_model.bin"]:
            if f in ["adapter_model.safetensors", "adapter_model.bin", "model.safetensors", "pytorch_model.bin"]:
                fpath = os.path.join(root, f)
                mtime = os.path.getmtime(fpath)
                if mtime > latest_time:
                    latest_time = mtime
                    best_path = fpath
                    
    return best_path

def extract_training_metrics(ckpt_dir):
    """Instead of relying on trainer_state.json, we now read the last loss directly from our real-time tracking CSV!"""
    import csv
    loss_csv_path = os.path.join(LOG_DIR, "epoch_loss_tracking_muon.csv")
    
    final_loss = None
    if os.path.exists(loss_csv_path):
        try:
            with open(loss_csv_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # We just grab the last loss value parsed for this node (or any node, as a fallback)
                    if row.get("loss"):
                        final_loss = float(row["loss"])
        except Exception:
            pass
            
    if final_loss is not None:
        import math
        perplexity = math.exp(final_loss) if final_loss < 20 else float('inf')
        return final_loss, perplexity
    return None, None


def main():
    if len(sys.argv) < 2:
        sys.exit(1)

    my_id = sys.argv[1]
    neighbors = sys.argv[2:]
    all_nodes = sorted([my_id] + neighbors)

    device = get_device(my_id)
    
    with open(os.path.join(BASE_DIR, "node_template.yaml"), "r") as f:
        template_config = yaml.safe_load(f)
    
    TRAINING_MODE = template_config.get("federated", {}).get("mode", "finetuning")
    # If lora is explicitly disabled, we are doing full-parameter fine-tuning which follows the pretraining logic
    if not template_config.get("lora", {}).get("enabled", True):
        TRAINING_MODE = "pretraining"
    
    if TRAINING_MODE == "pretraining":
        local_model_dir = os.path.join(MODEL_DIR, f"{my_id}_base_full")
        if not os.path.exists(local_model_dir):
            print(f"[{my_id}] Base model not found locally. Downloading from HuggingFace to {local_model_dir}...", file=sys.stderr)
            hf_model_name = template_config.get("model", {}).get("name", "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T")
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_tmp = AutoModelForCausalLM.from_pretrained(hf_model_name, torch_dtype=torch.bfloat16)
            tokenizer_tmp = AutoTokenizer.from_pretrained(hf_model_name)
            model_tmp.save_pretrained(local_model_dir)
            tokenizer_tmp.save_pretrained(local_model_dir)
            del model_tmp
            import gc
            gc.collect()

    log_runtime(
    my_id,
    "node_start",
    device=str(device),
    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    neighbors="|".join(neighbors),
    )

    env_malicious = os.environ.get("MALICIOUS_NODES", "")
    malicious_nodes = (
        [x.strip() for x in env_malicious.split(",")] if env_malicious.strip() else []
    )
    is_malicious = my_id in malicious_nodes

    my_model_path = os.path.join(MODEL_DIR, f"{my_id}_base_{'lora' if TRAINING_MODE == 'finetuning' else 'full'}.pth")
    my_delta_path = os.path.join(MODEL_DIR, f"{my_id}_delta.pth")
    my_state_path = os.path.join(STATE_DIR, f"{my_id}_state.json")

    total_epochs = template_config.get("federated", {}).get("total_epochs")
    if total_epochs is None:
        total_epochs = template_config.get("federated", {}).get("epochs")
    if total_epochs is None:
        total_epochs = template_config.get("training", {}).get("total_epochs")
    if total_epochs is None:
        total_epochs = template_config.get("training", {}).get("epochs", 0)
    try:
        total_epochs = int(total_epochs)
    except (ValueError, TypeError):
        total_epochs = 0

    # INITIALIZE STATE
    state = {"alpha": {}, "grad_alpha": {}, "score": 0.0, "round": 0}
    if os.path.exists(my_state_path):
        try:
            with open(my_state_path, "r") as f:
                loaded_state = json.load(f)
                for key in state:
                    if key in loaded_state:
                        state[key] = loaded_state[key]
        except:
            pass

    state["round"] += 1
    is_finished = (total_epochs > 0 and state["round"] >= total_epochs)
    if total_epochs > 0:
        print(f"[{my_id}] 🌐 Federated Round {state['round']}/{total_epochs}{' (FINAL EPOCH)' if is_finished else ''}", file=sys.stderr)
    else:
        print(f"[{my_id}] 🌐 Federated Round {state['round']} (continuous mode)", file=sys.stderr)

    fed_cfg = template_config.get("federated", {})
    for j in all_nodes:
        if j not in state["alpha"]:
            # Uniform by default: a peer we have never exchanged anything with starts
            # with the same weight as every other. (Legacy: trust_init: random.)
            state["alpha"][j] = trust.init_alpha(fed_cfg.get("trust_init", "uniform"), my_id, j)
            state["grad_alpha"][j] = 0.0

    alphas = torch.tensor([state["alpha"][j] for j in all_nodes], dtype=torch.float32)
    w_tensor = torch.softmax(alphas, dim=0)
    w_i = {all_nodes[idx]: float(w_tensor[idx]) for idx in range(len(all_nodes))}

    log_trust_scores(my_id, w_i)

    # 1. Bhaskera config preparation
    config_path, tokenized_path, ckpt_dir = prepare_bhaskera_config(my_id, is_malicious, TRAINING_MODE)

    try:
        # 2. The tokenized dataset must already exist: tokenization is a separate step that
        # runs once before training (scripts/tokenize_dataset.py). This only verifies it,
        # because a missing, truncated or other-model cache must stop the run, not be
        # silently rebuilt or trained on.
        tok_model = template_config.get("model", {}).get("name", "")
        tok_status = tokenized_cache.cache_status(tokenized_path, tok_model)
        if tok_status != tokenized_cache.READY:
            print(f"[{my_id}] ❌ {tokenized_cache.explain(tok_status, tokenized_path, tok_model)}", file=sys.stderr)
            sys.exit(1)

        if os.path.exists(tokenized_path):
            subfolders = [f.path for f in os.scandir(tokenized_path) if f.is_dir() and not f.name.startswith('.')]
            if subfolders:
                actual_tokenized_dir = subfolders[0]
                with open(config_path, "r") as f:
                    cfg = yaml.safe_load(f)
                cfg["data"]["tokenized_path"] = actual_tokenized_dir
                with open(config_path, "w") as f:
                    yaml.dump(cfg, f)

        # Initialize a long-lived private Ray cluster strictly for Training
        import ray
        dash_port = 8265 + (int(hashlib.md5(my_id.encode()).hexdigest()[:8], 16) % 1000)
        
        print(f"[{my_id}] Starting private Ray cluster...", file=sys.stderr)
        num_gpus = int(os.environ.get("SLAKSHNA_NUM_GPUS", "1"))
        import tempfile
        ray_temp_dir = os.path.join(tempfile.gettempdir(), f"ray_{my_id[:8]}")
        os.makedirs(ray_temp_dir, exist_ok=True)
        
        context = ray.init(
            _temp_dir=ray_temp_dir,
            dashboard_port=dash_port,
            num_gpus=num_gpus,
            include_dashboard=False,
            ignore_reinit_error=True
        )
        # LOCK the Ray Address in environment so Bhaskera subprocesses NEVER scan the machine
        os.environ["RAY_ADDRESS"] = context.address_info["address"]

        log_runtime(
        my_id,
        "ray_started",
        ray_address=context.address_info.get("address", ""),
        dashboard_port=str(dash_port),
        )

        # 3. Distributed Training with Bhaskera (LoRA fine-tuning)
        print(f"[{my_id}] Starting Bhaskera LLM Training...", file=sys.stderr)

        # Extract old_sd (base LoRA weights before training)
        old_sd = {}
        if TRAINING_MODE == "finetuning":
            old_adapter_path = os.path.join(MODEL_DIR, f"{my_id}_base_lora.pth")
            if os.path.exists(old_adapter_path):
                old_sd = torch.load(old_adapter_path, map_location=device, weights_only=True)
            else:
                old_adapter_path = get_adapter_path(ckpt_dir)
                if old_adapter_path:
                    if old_adapter_path.endswith(".safetensors"):
                        import safetensors.torch
                        old_sd_tmp = safetensors.torch.load_file(old_adapter_path)
                        old_sd = {k: v.to(device) for k, v in old_sd_tmp.items()}
                    else:
                        old_sd = torch.load(old_adapter_path, map_location=device, weights_only=True)
        
        loss_csv_path = os.path.join(LOG_DIR, "epoch_loss_tracking_muon.csv")
        csv_exists = os.path.isfile(loss_csv_path)
        
        with open(loss_csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not csv_exists:
                writer.writerow(["timestamp", "node_id", "epoch", "step", "loss", "perplexity", "samples", "tokens"])
                
            # Delete any .complete sentinels so Bhaskera doesn't resume its own DCP checkpoints
            for root, dirs, files in os.walk(ckpt_dir):
                for filename in files:
                    if filename == ".complete":
                        try:
                            os.remove(os.path.join(root, filename))
                        except Exception:
                            pass
                            
            # Calculate current epoch based on previous runs for this node
            current_epoch = 0
            last_samples = 0
            last_tokens = 0
            if os.path.exists(loss_csv_path):
                with open(loss_csv_path, "r") as f_read:
                    for line_csv in f_read:
                        parts = line_csv.strip().split(",")
                        if len(parts) >= 3 and parts[1] == my_id:
                            try:
                                ep = int(parts[2])
                                if ep >= current_epoch:
                                    current_epoch = ep
                                    if len(parts) >= 8:
                                        # Previously, `max(last_samples, int(parts[6]))` was used, which caused the 
                                        # script to get stuck indefinitely when the dataset was exhausted (since samples 
                                        # naturally drop back to 0 on a new dataset pass).
                                        last_samples = int(parts[6])
                                        last_tokens = int(parts[7])
                            except ValueError:
                                pass
            current_epoch += 1

            cmd = [sys.executable, "-m", "bhaskera.launcher.train", "--config", config_path, "--num-workers", str(num_gpus)]
            if last_samples > 0:
                cmd.extend(["--resume-samples", str(last_samples)])
            if last_tokens > 0:
                cmd.extend(["--resume-tokens", str(last_tokens)])

            process = subprocess.Popen(
                cmd, 
                cwd=ckpt_dir, 
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True
            )
            
            import re
            # Regex to match: [epoch 0][step 6] loss=2.2678 ... samples=8 tokens=16384
            pattern = re.compile(r"\[epoch\s+(\d+)\]\[step\s+(\d+)\]\s+loss=([0-9.]+).*?samples=(\d+)\s+tokens=(\d+)")

            steps_taken_in_this_round = 0
            crash_log_path = os.path.join(LOG_DIR, f"{my_id}_bhaskera_crash.log")
            with open(crash_log_path, "w") as crash_log:
                for line in process.stdout:
                    sys.stderr.write(line)
                    sys.stderr.flush()
                    crash_log.write(line)
                    crash_log.flush()
                    
                    match = pattern.search(line)
                    if match:
                        step = match.group(2)
                        loss_val = match.group(3)
                        samples_val = match.group(4)
                        tokens_val = match.group(5)
                        
                        # If samples="0" (from dataset exhaustion), then dont count it as a real training step.
                        if samples_val != "0":
                            steps_taken_in_this_round += 1
                            
                        loss_f = float(loss_val)
                        perplexity_val = math.exp(loss_f) if loss_f < 20 else float('inf')
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        writer.writerow([timestamp, my_id, str(current_epoch), step, loss_val, f"{perplexity_val:.4f}", samples_val, tokens_val])
                        f.flush()
                    
            process.wait()
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, process.args)

        # 3b. Log Training Performance (Loss & Perplexity)
        loss, perplexity = extract_training_metrics(ckpt_dir)
        if loss is not None:
            print(f"[{my_id}] Epoch Performance -> Loss: {loss:.4f} | Perplexity: {perplexity:.4f}", file=sys.stderr)
    finally:
        if 'ray' in sys.modules and ray.is_initialized():
            ray.shutdown()

    # # 4. Extract LoRA Weights (Delta) this we will share with peers
    # adapter_path = get_adapter_path(ckpt_dir)
    # delta_i = {}
    # if adapter_path:
    #     if adapter_path.endswith(".safetensors"):
    #         import safetensors.torch
    #         delta_i = safetensors.torch.load_file(adapter_path)
    #     else:
    #         delta_i = torch.load(adapter_path, map_location="cpu", weights_only=True)
    # else:
    #     # Fallback empty delta if training failed
    #     print(f"[{my_id}] WARNING: No LoRA weights found. Generating dummy.", file=sys.stderr)
    #     delta_i = {"dummy": torch.zeros(1)}

    # # Save delta (simulate the delta_i.pth format expected by peers)
    # delta_i_fp16 = {k: v.half() if torch.is_tensor(v) else v for k, v in delta_i.items()}
    # torch.save(delta_i_fp16, my_delta_path)
    # 4. Extract and Sparsify LoRA Weights
    from pathlib import Path
    from bhaskera.distributed.checkpoint import _dcp_load, _STEP_RE

    # Sort checkpoint directories by their .complete modification time rather than by step number. 
    # This ensures correct identification of the most recently written checkpoint, preventing issues when the step 
    # counter wraps around to 0 after finishing a dataset pass.
    step_dirs = sorted([
        p for p in Path(ckpt_dir).iterdir()
        if p.is_dir() and _STEP_RE.search(p.name) and (p / ".complete").exists()
    ], key=lambda p: os.path.getmtime(p / ".complete"))

    # If the dataset was exhausted and no real training steps were taken, bypass weight aggregation
    # to avoid computing a "garbage delta" that could permanently corrupt the _base_lora.pth weights.
    if steps_taken_in_this_round == 0:
        print(f"[{my_id}] No valid training steps taken in this round. Yielding zero delta.", file=sys.stderr)
        delta_i = {"dummy": torch.zeros(1, device=device)}
    elif step_dirs:
        latest_step_dir = str(step_dirs[-1])
        
        if TRAINING_MODE == "pretraining":
            # Pretraining (GaLore): Compute full-parameter difference
            local_model_dir = os.path.join(MODEL_DIR, f"{my_id}_base_full")
            from safetensors.torch import load_file
            import glob
            base_model_sd = {}
            sf_files = glob.glob(os.path.join(local_model_dir, "*.safetensors"))
            if sf_files:
                for sf in sf_files:
                    base_model_sd.update(load_file(sf))
            else:
                bin_files = glob.glob(os.path.join(local_model_dir, "*.bin"))
                for bin_file in bin_files:
                    base_model_sd.update(torch.load(bin_file, map_location="cpu", weights_only=True))
                    
            # DCP requires the exact structure to be pre-allocated! (sd: state_dict)
            model_sd = {k: torch.zeros_like(v) for k, v in base_model_sd.items()}
            _dcp_load({"model": model_sd}, os.path.join(latest_step_dir, "model"))
            
            delta_i = {}
            for k, v in model_sd.items():
                if k in base_model_sd:
                    # delta = new - old
                    delta_i[k] = v.to(device) - base_model_sd[k].to(device)
        else:
            # Finetuning (LoRA with FSDP): Load DCP checkpoint
            if old_sd:
                model_sd = {k: torch.zeros_like(v) for k, v in old_sd.items()}
                _dcp_load({"model": model_sd}, os.path.join(latest_step_dir, "model"))
                
                delta_i = {}
                for k, v in model_sd.items():
                    if k in old_sd:
                        delta_i[k] = v.to(device) - old_sd[k].to(device)
                    else:
                        delta_i[k] = v.to(device)
            else:
                # If old_sd is empty (epoch 1), generate shapes from peft config on meta device
                from transformers import AutoConfig, AutoModelForCausalLM
                from peft import get_peft_model, LoraConfig
                hf_model_name = template_config.get("model", {}).get("name", "meta-llama/Llama-2-7b-hf")
                with torch.device("meta"):
                    tmp_model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(hf_model_name))
                peft_config = LoraConfig(
                    r=template_config["lora"]["rank"],
                    lora_alpha=template_config["lora"]["alpha"],
                    lora_dropout=template_config["lora"]["dropout"],
                    target_modules=template_config["lora"]["target_modules"],
                    task_type="CAUSAL_LM"
                )
                peft_model = get_peft_model(tmp_model, peft_config)
                
                # Allocate CPU tensors for the trainable LoRA parameters
                trainable_keys = {k for k, v in peft_model.named_parameters() if v.requires_grad}
                model_sd = {k: torch.zeros_like(v, device="cpu") for k, v in peft_model.state_dict().items() if k in trainable_keys or "lora" in k}
                _dcp_load({"model": model_sd}, os.path.join(latest_step_dir, "model"))
                
                delta_i = {k: v.to(device) for k, v in model_sd.items()}
    else:
        adapter_path = get_adapter_path(ckpt_dir)
        if adapter_path:
            if adapter_path.endswith(".safetensors"):
                import safetensors.torch

                sd = safetensors.torch.load_file(adapter_path)
                sd = {k: v.to(device) for k, v in sd.items()}
            else:
                sd = torch.load(adapter_path, map_location=device, weights_only=True)
                
            if TRAINING_MODE == "finetuning":
                # [Local Training -> Delta Extraction]
                # Isolate the exact knowledge learned in this epoch by subtracting the initial base parameters 
                # (old_sd) from the newly trained parameters (sd) on a tensor-by-tensor basis.
                delta_i = {}
                for k, v in sd.items():
                    if k in old_sd:
                        delta_i[k] = v.to(device) - old_sd[k].to(device)
                    else:
                        delta_i[k] = v.to(device)
            else:
                local_model_dir = os.path.join(MODEL_DIR, f"{my_id}_base_full")
                from safetensors.torch import load_file
                import glob
                base_model_sd = {}
                sf_files = glob.glob(os.path.join(local_model_dir, "*.safetensors"))
                if sf_files:
                    for sf in sf_files:
                        base_model_sd.update(load_file(sf))
                else:
                    bin_files = glob.glob(os.path.join(local_model_dir, "*.bin"))
                    for bin_file in bin_files:
                        base_model_sd.update(torch.load(bin_file, map_location="cpu", weights_only=True))
                
                delta_i = {}
                for k, v in sd.items():
                    if k in base_model_sd:
                        delta_i[k] = v.to(device) - base_model_sd[k].to(device)
        else:
            delta_i = {"dummy": torch.zeros(1, device=device)}

    # [Security & DP] 
    # Apply L2 Norm Clipping to the isolated delta parameters. This prevents local node poisoning 
    # (Byzantine anomalies) from overpowering the global model consensus by capping extreme parameter updates.
    dp_delta_i = apply_differential_privacy_and_clipping(delta_i, max_norm=100.0, noise_multiplier=0.0)

    # Error Feedback: Load previous residual errors
    error_path = os.path.join(STATE_DIR, f"{my_id}_error_feedback.pth")
    if os.path.exists(error_path):
        saved_error = torch.load(error_path, map_location="cpu", weights_only=True)
        if not isinstance(saved_error, dict):
            saved_error = {}
    else:
        saved_error = {}

    residual_input = {}
    new_error = {}
    
    # [Error Feedback]
    # Add the un-transmitted residual gradients from the previous epoch back into the current delta 
    # to ensure no local learning is permanently lost due to the sparsification step.
    for k, v in dp_delta_i.items():
        if not torch.is_tensor(v) or not v.is_floating_point():
            print(f"[{my_id}] Skipping non-floating delta tensor {k}", file=sys.stderr)
            continue
        dense_val = v.detach().float().cpu()
        previous = saved_error.get(k)
        if (torch.is_tensor(previous) and previous.shape == dense_val.shape
                and previous.is_floating_point() and torch.isfinite(previous).all()):
            dense_val = dense_val + previous.float()
        residual_input[k] = dense_val

    if COMPRESSION_ENABLED:
        # [Sparsification, Quantization & Serialization]
        # Extracts the top-K highest magnitude parameters, reduces their precision (e.g., FP16/INT8), 
        # and serializes the tensor dictionary into a Base64 string for P2P network transmission.
        b64_delta, sparse_delta, transport_metrics = encode_delta_envelope(
            residual_input, sender=my_id, round_number=state.get("round")
        )
    else:
        # Legacy serialization fallback (Top-K Sparsity -> FP16 -> BytesIO -> Base64)
        sparse_delta = {k: sparsify_tensor(v, DELTA_SPARSITY).half() for k, v in residual_input.items()}
        buffer = io.BytesIO()
        torch.save(sparse_delta, buffer)
        b64_delta = base64.b64encode(buffer.getvalue()).decode("ascii")
        transport_metrics = {"dense_bytes": 0, "selected_count": 0, "index_bytes": 0,
                             "quantized_value_bytes": 0, "serialized_bytes": len(buffer.getvalue()),
                             "base64_bytes": len(b64_delta)}

    # Feed both pruning and int8 quantization error into the next round.
    for k, dense_val in residual_input.items():
        new_error[k] = (dense_val - sparse_delta[k].float().cpu()).float()

    # Persist the new error
    torch.save(new_error, error_path)
    
    log_runtime(
        my_id,
        "delta_encoded",
        quantizer=DELTA_QUANTIZATION if COMPRESSION_ENABLED else "legacy_fp16_dense_mask",
        reconstruction_error_norm=str(sum(v.norm().item() ** 2 for v in new_error.values()) ** 0.5),
        **{key: str(value) for key, value in transport_metrics.items()},
        local_delta_path=my_delta_path,
    )

    # We still save locally for our own base next epoch with secure file permissions
    torch.save({k: v.cpu() for k, v in dp_delta_i.items()}, my_delta_path)
    try:
        os.chmod(my_delta_path, 0o600)
    except Exception:
        pass

    # 5. Aggregate logic (Load from Network Cache with Security Verification)
    rust_data_dir = os.environ.get("IIITD_DATA_DIR", "")
    if not rust_data_dir:
        try:
            with open(f"/proc/{os.getppid()}/cmdline", "rb") as f:
                cmdline = f.read().split(b'\x00')
                cmdline = [c.decode('utf-8') for c in cmdline if c]
                if "--config" in cmdline:
                    config_path = cmdline[cmdline.index("--config") + 1]
                    import toml
                    with open(config_path, "r") as cfg_f:
                        rust_data_dir = toml.load(cfg_f).get("node", {}).get("data_dir", f"data_{my_id}")
                else:
                    rust_data_dir = f"data_{my_id}"
        except Exception:
            rust_data_dir = f"data_{my_id}"
    print(f"[{my_id}] 📁 Using data_dir: {rust_data_dir} (from env: {bool(os.environ.get('IIITD_DATA_DIR'))})", file=sys.stderr)
        
    NETWORK_DELTAS_DIR = os.path.join(rust_data_dir, "network_deltas")

    log_runtime(
        my_id,
        "network_delta_dir",
        rust_data_dir=rust_data_dir,
        network_deltas_dir=NETWORK_DELTAS_DIR,
    )

    # [Self-Aggregation]
    # We aggregate our own *sparsified* delta rather than our dense delta. The dropped weights 
    # (dense - sparse) have already been saved to the error feedback buffer for the next epoch.
    available_deltas = {my_id: decode_delta_envelope(b64_delta, device, allow_legacy=True)}
    for j in neighbors:
        n_delta_path = os.path.join(NETWORK_DELTAS_DIR, f"{j}_delta.b64")
        if os.path.exists(n_delta_path):
            try:
                with open(n_delta_path, "r") as f:
                    peer_b64 = f.read().strip()
                peer_delta = decode_delta_envelope(peer_b64, device)

                if not validate_peer_delta(peer_delta, max_allowed_norm=10.0):
                    print(f"[{my_id}] 🔒 SECURITY ALERT: Peer delta from {j} failed norm/sanity validation!", file=sys.stderr)
                    continue

                available_deltas[j] = peer_delta
                print(f"[{my_id}] ✅ Successfully verified and applied network delta from {j} via P2P", file=sys.stderr)
                log_runtime(
                    my_id,
                    "peer_delta_loaded",
                    peer_id=j,
                    peer_delta_path=n_delta_path,
                    status="success",
                )
            except Exception as e:
                print(
                    f"[{my_id}] Failed to load network delta from {j}: {e}",
                    file=sys.stderr,
                )

    # [Network Aggregation & Peer Evaluation]
    # Multiply each received peer's delta by its local trust score (reputation), 
    # then sum them together to form the global model update.
    # The softmax above covers every known peer, but only some deltas arrived. Rescale
    # over the ones we actually have, otherwise a missing peer's share silently
    # shrinks the aggregated update.
    w_eff = trust.renormalise(w_i, available_deltas.keys())
    missing = [j for j in all_nodes if j not in available_deltas]
    if missing:
        print(f"[{my_id}] No delta from {missing}; weights renormalised over {sorted(w_eff)}", file=sys.stderr)

    # Decision quality: does applying each peer's delta lower the loss on a probe set?
    eval_mode = fed_cfg.get("eval_mode", "both")  # cosine | heldout | both
    heldout_changes, heldout_base = {}, None
    if eval_mode in ("heldout", "both") and old_sd and TRAINING_MODE == "finetuning":
        peers_only = {j: d for j, d in available_deltas.items() if j != my_id}
        if peers_only:
            try:
                from federated_communication.peer_eval import evaluate_peers
                heldout_base, heldout_changes = evaluate_peers(
                    config_path, old_sd, peers_only, device,
                    method=fed_cfg.get("eval_method", "first_order"),
                    n_batches=int(fed_cfg.get("eval_batches", 4)),
                    seed=int(state["round"]),
                    max_len=int(fed_cfg.get("eval_max_len", 1024)),
                )
                print(f"[{my_id}] Probe loss {heldout_base:.4f}; per-peer loss change "
                      f"{ {k: round(v, 5) for k, v in heldout_changes.items()} }", file=sys.stderr)
            except Exception as e:
                print(f"[{my_id}] Decision-quality probe unavailable ({type(e).__name__}: {e}); "
                      f"using cosine similarity only", file=sys.stderr)
                heldout_changes, heldout_base = {}, None

    delta_agg = aggregate_deltas(available_deltas, w_eff)

    # Save aggregated LoRA as base for next epoch OR apply full-model updates
    adapter_info = {}
    if TRAINING_MODE == "finetuning":
        # Inject aggregated weights back into the Bhaskera checkpoint dir!
        final_sd = {}
        for k in delta_agg:
            if k in old_sd:
                final_sd[k] = old_sd[k].cpu() + delta_agg[k].cpu()
            else:
                final_sd[k] = delta_agg[k].cpu()
        
        # Overwrite the latest checkpoint so Bhaskera resumes from the globally aggregated state
        adapter_path = get_adapter_path(ckpt_dir)
        if adapter_path:
            if adapter_path.endswith(".safetensors"):
                from safetensors.torch import save_file
                save_file(final_sd, adapter_path)
            else:
                torch.save(final_sd, adapter_path)
        
        # Also keep a copy in models dir just for backwards compatibility
        my_model_path = os.path.join(MODEL_DIR, f"{my_id}_base_lora.pth")
        torch.save(final_sd, my_model_path)
        
        sync_interval = template_config.get("checkpoint", {}).get("sync_interval", 1)
        if state["round"] % sync_interval == 0:
            sync_ckpt_dir = os.path.join(MODEL_DIR, f"sync_ckpt_{my_id}")
            os.makedirs(sync_ckpt_dir, exist_ok=True)
            sync_path = os.path.join(sync_ckpt_dir, f"sync_round_{state['round']}.pth")
            torch.save(final_sd, sync_path)

        # Federated inference: publish this round's aggregated adapter as a
        # content-addressed PEFT dir. Never allowed to break training.
        if os.environ.get("SLAKSHNA_INFERENCE_ENABLED") == "1" and rust_data_dir:
            try:
                from federated_inference.adapter_export import export_adapter
                lora_cfg = template_config.get("lora", {})
                adapter_info = export_adapter(
                    final_sd,
                    data_dir=rust_data_dir,
                    node_id=my_id,
                    round_num=state["round"],
                    base_model=template_config.get("model", {}).get("name", ""),
                    rank=lora_cfg.get("rank", lora_cfg.get("r")),
                    alpha=lora_cfg.get("alpha"),
                    dropout=lora_cfg.get("dropout", 0.0),
                    target_modules=lora_cfg.get("target_modules"),
                    kind="aggregated",
                )
                # Experiments: also export this node's own (pre-aggregation) fine-tuned adapter.
                # SLAKSHNA_EXPORT_KIND=local publishes that one (a personalised adapter) instead of
                # the aggregated one; both always stay on disk, addressed by hash.
                if "delta_i" in dir() and delta_i and "dummy" not in delta_i:
                    local_sd = {}
                    for k, v in delta_i.items():
                        base = old_sd[k].cpu() if k in old_sd else None
                        local_sd[k] = (base + v.cpu()) if base is not None else v.cpu()
                    local_info = export_adapter(
                        local_sd,
                        data_dir=rust_data_dir,
                        node_id=my_id,
                        round_num=state["round"],
                        base_model=template_config.get("model", {}).get("name", ""),
                        rank=lora_cfg.get("rank", lora_cfg.get("r")),
                        alpha=lora_cfg.get("alpha"),
                        dropout=lora_cfg.get("dropout", 0.0),
                        target_modules=lora_cfg.get("target_modules"),
                        kind="local",
                    )
                    if os.environ.get("SLAKSHNA_EXPORT_KIND", "aggregated") == "local":
                        adapter_info = local_info
            except Exception as e:
                print(f"[{my_id}] adapter export failed (training unaffected): {e}", file=sys.stderr)
    else:
        # Pretraining: Apply delta to base model and save
        local_model_dir = os.path.join(MODEL_DIR, f"{my_id}_base_full")
        from transformers import AutoModelForCausalLM
        print(f"[{my_id}] Applying full-parameter aggregated updates to base model...", file=sys.stderr)
        model_tmp = AutoModelForCausalLM.from_pretrained(local_model_dir, torch_dtype=torch.bfloat16)
        sd = model_tmp.state_dict()
        for k, update in delta_agg.items():
            if k in sd:
                # Apply delta: base = base + delta
                sd[k] += update.cpu().to(sd[k].dtype)
        model_tmp.load_state_dict(sd)
        model_tmp.save_pretrained(local_model_dir)
        
        sync_interval = template_config.get("checkpoint", {}).get("sync_interval", 1)
        if state["round"] % sync_interval == 0:
            sync_ckpt_dir = os.path.join(MODEL_DIR, f"sync_ckpt_{my_id}")
            os.makedirs(sync_ckpt_dir, exist_ok=True)
            sync_path = os.path.join(sync_ckpt_dir, f"sync_round_{state['round']}")
            model_tmp.save_pretrained(sync_path)
            
        del model_tmp
        import gc
        gc.collect()

    # Evaluate improvement (Cosine Similarity Peer Evaluation)
    try:
        final_epoch_score = loss if loss is not None else 999.0
    except NameError:
        final_epoch_score = 999.0

    # Compute Cosine Similarity for peer improvements
    flat_delta_i = flatten_tensors(delta_i).float()
    peer_improvements = {}

    if flat_delta_i.numel() > 0:
        for j, d_j in available_deltas.items():
            if j == my_id:
                peer_improvements[j] = 1.0
                continue
            flat_d_j = flatten_tensors(d_j).float()
            if flat_d_j.shape == flat_delta_i.shape:
                sim = torch.nn.functional.cosine_similarity(
                    flat_delta_i, flat_d_j, dim=0
                ).item()
                peer_improvements[j] = sim
            else:
                peer_improvements[j] = 0.0
    else:
        for j in available_deltas:
            peer_improvements[j] = 0.0

    # Trust update
    beta = template_config.get("federated", {}).get("trust_beta", 0.1)
    decision_weight = 1.0 if eval_mode == "heldout" else float(fed_cfg.get("decision_weight", 0.5))
    rel_scale = float(fed_cfg.get("utility_rel_scale", 0.01))
    # Training trust = cosine agreement + validated loss change from the peer's own delta.
    # Only peers' contributions are evidence: a node never scores itself (its cosine with
    # itself is always 1.0, which used to inflate its own weight every round).
    signals = {}
    peer_evidence = {}
    for j in available_deltas:
        if j == my_id:
            continue
        cos_j = peer_improvements.get(j, 0.0)  # alignment of update direction, in [-1, 1]
        util_j = None
        if eval_mode != "cosine" and j in heldout_changes and heldout_base is not None:
            util_j = trust.utility_from_loss_change(heldout_changes[j], heldout_base, rel_scale)
        signals[j] = trust.combine_signal(cos_j, util_j, decision_weight)
        # NaN/inf would make the whole output line invalid JSON for the Rust node.
        finite = lambda v: float(v) if v is not None and math.isfinite(float(v)) else None
        peer_evidence[j] = {
            "cosine": finite(cos_j) or 0.0,
            "loss_change": finite(heldout_changes.get(j)),  # None when the probe did not run
            "utility": finite(util_j),
            "signal": finite(signals[j]) or 0.0,
        }
        log_runtime(
            my_id,
            "peer_signal",
            peer_id=j,
            cosine=f"{cos_j:.6f}",
            loss_change="" if j not in heldout_changes else f"{heldout_changes[j]:.8f}",
            utility="" if util_j is None else f"{util_j:.6f}",
            signal=f"{signals[j]:.6f}",
        )
    # Peers with evidence move; every score decays towards uniform trust.
    trust.update_alpha(state["alpha"], w_eff, signals, beta)

    # Report the trust this round's evidence produced (not the pre-update weights, which
    # lagged one round), relative to the other peers only.
    w_after = trust.softmax_weights(state["alpha"], all_nodes)
    w_report = trust.renormalise(w_after, [j for j in available_deltas if j != my_id])

    score = final_epoch_score
    state["score"] = score
    with open(my_state_path, "w") as f:
        json.dump(state, f)

    # Convert delta_agg back to something hashable
    model_hash_input = "".join(
        [
            f"{k}{torch.sum(v).item() if torch.is_tensor(v) else v}"
            for k, v in delta_agg.items()
        ]
    )
    model_hash = hashlib.sha256(model_hash_input.encode()).hexdigest()

    # output = {
    #     "validation_score": float(score),
    #     "model_hash": model_hash,
    #     "weights": w_i,
    #     "metadata": f"Acc: {accuracy_percentage:.1f}% | Malicious: {is_malicious} | Mode: LLM LoRA",
    # }
    # print(json.dumps(output))
    output = {
        "validation_score": float(score),
        "model_hash": model_hash,
        "weights": w_report,
        "peer_evidence": peer_evidence,  # per peer: cosine, validated loss change, signal
        "metadata": f"Loss: {score:.4f} | Mode: SparseLoCo | Delta: {DELTA_FORMAT}/v{DELTA_VERSION}",
        "compressed_delta": b64_delta,  # Sending the actual weights to Rust
        "round": state["round"],
        "total_epochs": total_epochs,
        "is_finished": is_finished
    }
    output.update(adapter_info)  # empty unless federated inference is enabled
    print(json.dumps(output))


if __name__ == "__main__":
    main()