# train_lora.py
import mlx.core as mx
from mlx_lm.utils import generate
from mlx_lm.models.llama import LoRALinear
from mlx_lm.tuner.custom_llm_tuner import LoRAConfig, train
from datasets import load_from_disk
import json

# Load base model from HuggingFace
model_id = "LiquidAI/LFM2.5-1.2B-Thinking"

# LoRA config: aggressive but safe for 1.2B
lora_config = LoRAConfig(
    rank=32,  # Increased rank for quality (default is 8)
    lora_alpha=64,  # Scale factor
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "o_proj", "mlp"],  # Attend + FFN layers
)

# Load dataset
train_data = load_from_disk("./data/training_mix")
# 80/20 split
train_size = int(0.8 * len(train_data))
train_dataset = train_data[:train_size]
eval_dataset = train_data[train_size:]

# Training hyperparameters
train_config = {
    "lr": 1e-4,  # Lower LR for fine-tuning
    "batch_size": 4,  # Unified memory can handle 4-8 with LoRA
    "num_epochs": 3,
    "gradient_accumulation_steps": 2,
    "warmup_steps": 100,
    "log_every_n_steps": 10,
    "eval_every_n_steps": 100,
    "save_every_n_steps": 200,
    "max_seq_length": 2048,  # Native LFM2.5 context; extend later
}

# Train
trained_model = train(
    model_id=model_id,
    train_data=train_dataset,
    val_data=eval_dataset,
    lora_config=lora_config,
    output_dir="./checkpoints/go_thinker_v1",
    **train_config
)

print("✓ LoRA training complete. Weights saved to ./checkpoints/go_thinker_v1")