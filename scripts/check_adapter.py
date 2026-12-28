#!/usr/bin/env python3
"""Check that BharatGen's scoring program will really use an adapter trained by Bhaskera.

Loads the adapter with the same call as their x1_2_rerank.py, then compares every number with the
saved file. Uses no dataset text and no GPU.
    python scripts/check_adapter.py ml_states/il_pcsr_tiny/step_0000003
"""
import sys

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"  # the exact model version BharatGen used

folder = sys.argv[1]
saved = load_file(f"{folder}/adapter_model.safetensors")
original = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(original, folder)
# PEFT adds the adapter's name, "default", to each tensor's name; the saved file doesn't have it.
loaded = {name.replace(".default.", "."): numbers for name, numbers in model.named_parameters() if "lora_" in name}

if loaded.keys() != saved.keys():
    sys.exit(f"STOP: the names differ: {len(saved)} tensors saved, {len(loaded)} loaded.")
if not all(torch.equal(loaded[name].float(), saved[name]) for name in saved):
    sys.exit("STOP: some numbers were not loaded.")
if not all(numbers.any() for numbers in saved.values()):
    sys.exit("STOP: part of the adapter is still all zeros, so it was not trained.")
settings = model.peft_config["default"]
print(f"PASS: all {len(saved)} tensors loaded and trained "
      f"(r {settings.r}, alpha {settings.lora_alpha}, layers {sorted(settings.target_modules)})")
