"""Small add-on that makes Bhaskera follow BharatGen's L0 recipe. Bhaskera's own code stays unchanged.

Bhaskera imports this file because scripts/reranker_il_pcsr.yaml names it under "plugins". Start
training with PYTHONPATH="$PWD/scripts" so that Bhaskera can find it. It replaces three functions:

build_reranker   also saves GPU memory (gradient checkpointing: recalculate values instead of storing
                 them all) and freezes the scoring head, so only the LoRA adapter is trained.
build_scheduler  lowers the learning rate in a straight line instead of along a curve.
train_reranker   also reports the time and the most GPU memory used.
"""
import logging
import os
import time
from pathlib import Path

import torch
from torch.optim.lr_scheduler import LambdaLR

import bhaskera.reranker.model as reranker_model
import bhaskera.reranker.trainer as reranker_trainer

REPO = Path(__file__).resolve().parent.parent

os.environ["RAY_USAGE_STATS_ENABLED"] = "0"  # Ray (Bhaskera's launcher) reports usage online by default
# So the training process prints its progress lines, each with the time.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

original_build_reranker = reranker_model.build_reranker
original_train_reranker = reranker_trainer.train_reranker


def build_reranker(cfg, device):
    # Ray starts training in another folder, so turn the settings file's short paths into full ones.
    cfg.model.name = str(REPO / cfg.model.name)
    cfg.data.train_path = str(REPO / cfg.data.train_path)
    cfg.data.val_path = str(REPO / cfg.data.val_path)
    cfg.checkpoint.save_dir = str(REPO / cfg.checkpoint.save_dir)
    if not Path(cfg.model.name).is_dir():
        raise FileNotFoundError(f"{cfg.model.name} is missing. Run scripts/check_reranker_head.py first.")

    model, tokenizer = original_build_reranker(cfg, device)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    trained = 0
    for name, numbers in model.named_parameters():
        numbers.requires_grad = "lora_" in name
        trained += numbers.numel() if numbers.requires_grad else 0
    logger.info(f"Add-on: memory saving on, scoring head frozen, training {trained:,} LoRA numbers")
    return model, tokenizer


def build_scheduler(optimizer, train_cfg):
    """The same formula as BharatGen's reranker_training.py."""
    steps, warmup = train_cfg.max_steps, train_cfg.warmup_steps
    logger.info(f"Add-on: straight-line learning rate, {warmup} warm-up steps of {steps}")
    return LambdaLR(optimizer, lambda i: min((i + 1) / warmup, max(0.0, (steps - i) / max(1, steps - warmup))))


def train_reranker(**kwargs):
    start = time.time()
    original_train_reranker(**kwargs)
    logger.info(f"Add-on: finished in {time.time() - start:.0f} seconds, "
                f"at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GB of GPU memory")


reranker_model.build_reranker = build_reranker
reranker_trainer.build_scheduler = build_scheduler
reranker_trainer.train_reranker = train_reranker
