from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "model" / "src"))

from arce_release.data import (
    ARCECollator, CounterfactualPairCollator, CounterfactualPairs, Rows, read_jsonl,
)
from arce_release.metrics import choose_f1_threshold
from arce_release.model import MODELS_512, build_model
from arce_release.training import (
    classification_loss, positive_weights, role_swap_margin_loss, selector_loss,
)

def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


def batches(loader):
    while True:
        yield from loader


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    labels, scores = [], []
    for batch in loader:
        output = model(move(batch, device))
        mask = batch["targets"]["core_mask"].numpy().astype(bool)
        labels.extend(batch["targets"]["y_core"].numpy()[mask].tolist())
        scores.extend(torch.sigmoid(output["core_logit"]).float().cpu().numpy()[mask].tolist())
    y, p = np.asarray(labels), np.asarray(scores)
    if len(np.unique(y)) != 2:
        raise ValueError("validation requires both positive and negative observed CORE labels")
    return float(average_precision_score(y, p)), choose_f1_threshold(y, p)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "model/configs/arce.json")
    parser.add_argument("--model", choices=MODELS_512)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role-pairs", type=Path)
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    train_config = config["training"]
    name = args.model or config["model_name"]
    full = name in {"ARCE_FULL_CONTROLLED_512", "ARCE_FULL_512"}
    use_pairs = full and float(train_config["role_swap_loss_weight"]) != 0
    if use_pairs and args.role_pairs is None:
        parser.error("full ARCE training requires --role-pairs")
    if not use_pairs and args.role_pairs is not None:
        parser.error("this model/configuration does not use --role-pairs")

    seed = int(train_config["seed"]) if args.seed is None else args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    rows = read_jsonl(args.train)
    validation_rows = read_jsonl(args.validation)
    if not rows or not validation_rows:
        parser.error("training and validation inputs must both contain records")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True, use_fast=True)
    collator = ARCECollator(
        tokenizer=tokenizer,
        max_wordpieces=int(config["max_wordpieces_per_call"]),
        max_elements=int(config["max_elements"]),
        role_budget_ratio=config["role_budget_ratio"],
    )
    micro = int(train_config["micro_batch_size"])
    effective = int(train_config["effective_batch_size"])
    if micro <= 0 or effective < micro or effective % micro:
        parser.error("effective batch size must be a positive multiple of micro batch size")
    accumulation = effective // micro
    train_loader = DataLoader(
        Rows(rows), batch_size=micro, shuffle=True, collate_fn=collator,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        Rows(validation_rows), batch_size=micro, shuffle=False, collate_fn=collator,
    )
    pairs = None
    if use_pairs:
        role_pairs = read_jsonl(args.role_pairs)
        if not role_pairs:
            parser.error("--role-pairs must contain training pairs")
        pairs = batches(DataLoader(
            CounterfactualPairs(role_pairs),
            batch_size=int(train_config["role_swap_micro_batch_size"]),
            shuffle=True, collate_fn=CounterfactualPairCollator(collator),
            generator=torch.Generator().manual_seed(seed + 1),
        ))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        name, args.encoder, int(config["max_elements"]), int(config["work_dim"]),
        float(config["dropout"]), int(config["stream_layers"]),
        int(config["attention_heads"]), int(config["ffn_dim"]),
    ).to(device)
    model.encoder.gradient_checkpointing_enable()
    label_weight, core_weight = positive_weights(rows)
    label_weight = label_weight.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    max_steps = int(train_config["max_steps"]) if args.max_steps is None else args.max_steps
    if max_steps < 1:
        parser.error("--max-steps must be positive")
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(max_steps * float(train_config["warmup_ratio"])), max_steps,
    )
    def autocast():
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    args.output.mkdir(parents=True, exist_ok=True)
    select_from = min(max_steps, int(train_config["minimum_steps_before_early_stop"]))
    best_score, best_step, best_threshold = -float("inf"), 0, None
    stale = 0
    optimizer.zero_grad(set_to_none=True)
    train_batches = batches(train_loader)
    for step in range(1, max_steps + 1):
        model.train()
        for _ in range(accumulation):
            batch = move(next(train_batches), device)
            with autocast():
                output = model(batch)
                loss = classification_loss(output, batch["targets"], label_weight, core_weight)
                if full:
                    loss = loss + float(train_config["element_loss_weight"]) * selector_loss(
                        output["selector_probabilities"], batch["targets"], int(config["max_elements"]),
                    )
                loss = (loss + output["aux_loss"]) / accumulation
            loss.backward()
        if pairs is not None and step % int(train_config["role_swap_interval"]) == 0:
            pair = move(next(pairs), device)
            with autocast():
                original = model(pair["original"])["core_logit"]
                swapped = model(pair["counterfactual"])["core_logit"]
                cf = float(train_config["role_swap_loss_weight"]) * role_swap_margin_loss(
                    original, swapped, float(train_config["role_swap_margin"]),
                )
            cf.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if step % int(train_config["evaluation_interval"]) == 0 or step == max_steps:
            score, threshold = validate(model, validation_loader, device)
            if step < select_from:
                continue
            if score > best_score:
                best_score, best_step, best_threshold = score, step, threshold
                stale = 0
                torch.save({
                    "model": model.state_dict(), "model_name": name, "seed": seed, "step": step,
                    "validation_auprc": score, "validation_core_threshold": threshold,
                }, args.output / "best_checkpoint.pt")
            else:
                stale += 1
                if stale >= int(train_config["early_stop_patience"]):
                    break
    (args.output / "training_summary.json").write_text(json.dumps({
        "model": name, "seed": seed, "best_step": best_step, "best_validation_auprc": best_score,
        "validation_core_threshold": best_threshold,
    }, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
