"""
Training configuration for Vietnamese Question Generation
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# Model
BASE_MODEL = "VietAI/vit5-base"  # Base model to finetune
# BASE_MODEL = "VietAI/vit5-large"  # Larger model (needs more VRAM)

# Dataset
DATASET_NAME = "DANGDOCAO/GeneratingQuestions"
TRAIN_FILE = os.path.join(DATA_DIR, "train.json")
VAL_FILE = os.path.join(DATA_DIR, "val.json")

# Training hyperparameters
TRAINING_CONFIG = {
    "output_dir": OUTPUT_DIR,
    "num_train_epochs": 5,
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 4,  # Effective batch size = 4 * 4 = 16
    "learning_rate": 3e-5,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "lr_scheduler_type": "cosine",
    "logging_steps": 100,
    "eval_steps": 500,
    "save_steps": 500,
    "eval_strategy": "steps",
    "save_strategy": "steps",
    "load_best_model_at_end": True,
    "metric_for_best_model": "eval_loss",
    "greater_is_better": False,
    "save_total_limit": 3,
    "fp16": True,  # Mixed precision (set False if no GPU)
    "dataloader_num_workers": 4,
    "report_to": "none",  # or "wandb" if using weights & biases
}

# Model config
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 64

# Input format: "generate question: {context} answer: {answer}"
# Output format: "{question}"
INPUT_PREFIX = "generate question: "
ANSWER_PREFIX = " answer: "
