"""
DocVision-AI: Training Module
================================
Implements LoRA / PEFT fine-tuning of Qwen2-VL using TRL's SFTTrainer.

Features:
  - 4-bit BitsAndBytes quantisation
  - LoRA via PEFT (rank, alpha, dropout configurable)
  - Mixed precision (BF16)
  - Gradient checkpointing + gradient accumulation
  - Per-epoch evaluation with field accuracy metric
  - Early stopping
  - TensorBoard logging
  - Fixed random seed for reproducibility
  - Experiment YAML override support
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.utils import (
    EXTRACTION_FIELDS,
    build_extraction_prompt,
    compute_field_accuracy,
    count_trainable_parameters,
    get_logger,
    load_yaml_config,
    merge_configs,
    parse_json_output,
    set_seed,
)

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------


class DocVisionCollator:
    """Data collator for VLM fine-tuning.

    Formats each sample into the chat-template conversation format expected
    by Qwen2-VL and produces model-ready tensors via the processor.

    Args:
        processor: HuggingFace AutoProcessor for the VLM.
        max_length: Maximum token sequence length.
    """

    def __init__(self, processor: Any, max_length: int = 2048) -> None:
        self.processor = processor
        self.max_length = max_length
        self.prompt = build_extraction_prompt(include_confidence=True)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images: List[Image.Image] = [item["image"] for item in batch]
        answers: List[str] = [item["answer"] for item in batch]

        texts = []
        for answer in answers:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": self.prompt},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            try:
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            except Exception:
                text = f"User: <image>\n{self.prompt}\nAssistant: {answer}"
            texts.append(text)

        batch_inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )

        # Labels = input_ids with prompt tokens masked (-100)
        labels = batch_inputs["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        batch_inputs["labels"] = labels

        return dict(batch_inputs)


# ---------------------------------------------------------------------------
# LoRA Setup
# ---------------------------------------------------------------------------


def get_lora_config(model_cfg: Dict[str, Any], experiment_cfg: Optional[Dict[str, Any]] = None) -> Any:
    """Build a PEFT LoRAConfig from model and experiment configurations.

    Args:
        model_cfg: Model configuration dict (from ``model_config.yaml``).
        experiment_cfg: Optional experiment override dict.

    Returns:
        :class:`peft.LoraConfig` instance.
    """
    from peft import LoraConfig, TaskType  # type: ignore

    base = model_cfg.get("lora", {})
    exp = experiment_cfg or {}

    rank = exp.get("lora_rank", base.get("default_rank", 8))
    alpha = exp.get("lora_alpha", base.get("default_alpha", 16))
    dropout = exp.get("lora_dropout", base.get("default_dropout", 0.05))
    target_modules = base.get("target_modules", ["q_proj", "v_proj"])
    bias = base.get("bias", "none")

    logger.info(
        "LoRA config — rank=%d | alpha=%d | dropout=%.2f | target_modules=%s",
        rank, alpha, dropout, target_modules,
    )
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=target_modules,
        bias=bias,
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
    )


# ---------------------------------------------------------------------------
# Metrics Callback
# ---------------------------------------------------------------------------


def compute_metrics_fn(processor: Any) -> Any:
    """Return a compute_metrics function compatible with HuggingFace Trainer.

    Args:
        processor: VLM processor used for decoding predictions.

    Returns:
        Callable that accepts ``EvalPrediction`` and returns a metrics dict.
    """

    def compute_metrics(eval_pred: Any) -> Dict[str, float]:
        predictions, labels = eval_pred.predictions, eval_pred.label_ids

        # Decode predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        if predictions.ndim == 3:
            predictions = predictions.argmax(-1)

        # Replace -100 in labels with pad token id
        labels = np.where(labels != -100, labels, processor.tokenizer.pad_token_id)

        pred_texts = processor.batch_decode(predictions, skip_special_tokens=True)
        label_texts = processor.batch_decode(labels, skip_special_tokens=True)

        pred_dicts = [parse_json_output(t) for t in pred_texts]
        gt_dicts = [parse_json_output(t) for t in label_texts]

        accuracy_map = compute_field_accuracy(pred_dicts, gt_dicts)

        metrics = {f"field_{k}_acc": v for k, v in accuracy_map.items()}
        metrics["eval_field_accuracy"] = accuracy_map.get("overall", 0.0)
        return metrics

    return compute_metrics


# ---------------------------------------------------------------------------
# Trainer Factory
# ---------------------------------------------------------------------------


def build_trainer(
    model: Any,
    processor: Any,
    train_dataset: Any,
    eval_dataset: Any,
    training_cfg: Dict[str, Any],
    model_cfg: Dict[str, Any],
    experiment_cfg: Optional[Dict[str, Any]] = None,
) -> Any:
    """Construct a TRL SFTTrainer with all training arguments.

    Args:
        model: PEFT-wrapped or base model.
        processor: VLM processor.
        train_dataset: Training :class:`DocumentDataset`.
        eval_dataset: Validation :class:`DocumentDataset`.
        training_cfg: Training configuration dict.
        model_cfg: Model configuration dict.
        experiment_cfg: Optional experiment-specific overrides.

    Returns:
        Configured :class:`trl.SFTTrainer`.
    """
    from transformers import EarlyStoppingCallback, TrainingArguments  # type: ignore
    from trl import SFTTrainer  # type: ignore

    exp = experiment_cfg or {}
    t = training_cfg.get("training", training_cfg)

    output_dir = exp.get("output_dir", t.get("output_dir", "./models/checkpoints"))
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=exp.get("num_train_epochs", t.get("num_train_epochs", 10)),
        per_device_train_batch_size=t.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=t.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=t.get("gradient_accumulation_steps", 8),
        learning_rate=t.get("learning_rate", 2e-4),
        weight_decay=t.get("weight_decay", 0.01),
        warmup_ratio=t.get("warmup_ratio", 0.05),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        save_strategy=t.get("save_strategy", "epoch"),
        evaluation_strategy=t.get("evaluation_strategy", "epoch"),
        load_best_model_at_end=t.get("load_best_model_at_end", True),
        metric_for_best_model=t.get("metric_for_best_model", "eval_field_accuracy"),
        greater_is_better=t.get("greater_is_better", True),
        fp16=t.get("fp16", False),
        bf16=t.get("bf16", True),
        gradient_checkpointing=t.get("gradient_checkpointing", True),
        dataloader_num_workers=t.get("dataloader_num_workers", 2),
        remove_unused_columns=False,
        report_to=t.get("report_to", "tensorboard"),
        logging_dir=t.get("logging_dir", "./results/tensorboard"),
        logging_steps=t.get("logging_steps", 10),
        seed=t.get("seed", 42),
        data_seed=t.get("data_seed", 42),
        save_total_limit=t.get("save_total_limit", 3),
        push_to_hub=False,
        optim=t.get("optim", "paged_adamw_8bit"),
        max_grad_norm=t.get("max_grad_norm", 1.0),
        label_names=["labels"],
    )

    collator = DocVisionCollator(
        processor=processor,
        max_length=training_cfg.get("sft_config", {}).get("max_seq_length", 2048),
    )

    callbacks = []
    es_cfg = training_cfg.get("early_stopping", {})
    if es_cfg.get("enabled", True):
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=es_cfg.get("patience", 3),
                early_stopping_threshold=es_cfg.get("min_delta", 0.001),
            )
        )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics_fn(processor),
        callbacks=callbacks if callbacks else None,
        tokenizer=processor.tokenizer,
    )
    return trainer


# ---------------------------------------------------------------------------
# Main Training Entry Point
# ---------------------------------------------------------------------------


def run_training(
    model_config_path: str = "configs/model_config.yaml",
    training_config_path: str = "configs/training_config.yaml",
    data_config_path: str = "configs/data_config.yaml",
    experiment_config_path: Optional[str] = None,
) -> None:
    """Execute the full training pipeline for a single experiment.

    Args:
        model_config_path: Path to model configuration YAML.
        training_config_path: Path to training configuration YAML.
        data_config_path: Path to data configuration YAML.
        experiment_config_path: Optional path to experiment-specific YAML override.
    """
    # --- Load configs ---
    model_cfg = load_yaml_config(model_config_path)
    training_cfg = load_yaml_config(training_config_path)
    data_cfg = load_yaml_config(data_config_path)
    experiment_cfg: Dict[str, Any] = {}

    if experiment_config_path:
        exp_raw = load_yaml_config(experiment_config_path)
        experiment_cfg = merge_configs(
            exp_raw.get("model", {}),
            exp_raw.get("training", {}),
            exp_raw.get("evaluation", {}),
        )
        logger.info("Experiment config loaded: %s", exp_raw.get("experiment", {}).get("name"))

    seed = training_cfg.get("training", {}).get("seed", 42)
    set_seed(seed)

    # Skip training if experiment says so (e.g., baseline)
    if experiment_cfg.get("skip_training", False):
        logger.info("Experiment is configured for zero-shot evaluation only. Skipping training.")
        return

    # --- Load model & processor ---
    from src.inference import load_model_and_processor

    model, processor = load_model_and_processor(model_cfg.get("model", model_cfg))

    # --- Apply LoRA if requested ---
    use_lora = experiment_cfg.get("use_lora", True)
    if use_lora:
        from peft import get_peft_model, prepare_model_for_kbit_training  # type: ignore

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        lora_config = get_lora_config(model_cfg.get("model", model_cfg), experiment_cfg)
        model = get_peft_model(model, lora_config)

        trainable, total = count_trainable_parameters(model)
        logger.info(
            "PEFT model ready — trainable: %s / %s (%.2f%%)",
            f"{trainable:,}", f"{total:,}", 100.0 * trainable / total,
        )
        model.print_trainable_parameters()

    # --- Build dataset ---
    from src.dataset import build_dataset
    from src.utils import build_extraction_prompt as bep

    prompt = bep(include_confidence=True)
    train_ds, val_ds, test_ds = build_dataset(
        data_cfg.get("dataset", data_cfg), processor, prompt, seed=seed
    )

    # --- Train ---
    trainer = build_trainer(
        model=model,
        processor=processor,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        training_cfg=training_cfg,
        model_cfg=model_cfg.get("model", model_cfg),
        experiment_cfg=experiment_cfg,
    )

    logger.info("Starting training...")
    train_result = trainer.train()
    logger.info("Training complete. Metrics: %s", train_result.metrics)

    # --- Save best model ---
    output_dir = experiment_cfg.get("output_dir", training_cfg.get("training", {}).get("output_dir", "./models/checkpoints"))
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    logger.info("Model saved to: %s", output_dir)

    # --- Save training metrics ---
    from src.utils import save_json
    save_json(train_result.metrics, Path(output_dir) / "training_metrics.json")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DocVision-AI Training Pipeline")
    parser.add_argument("--model-config", default="configs/model_config.yaml")
    parser.add_argument("--training-config", default="configs/training_config.yaml")
    parser.add_argument("--data-config", default="configs/data_config.yaml")
    parser.add_argument("--experiment", default=None, help="Path to experiment YAML (optional)")
    args = parser.parse_args()

    run_training(
        model_config_path=args.model_config,
        training_config_path=args.training_config,
        data_config_path=args.data_config,
        experiment_config_path=args.experiment,
    )
