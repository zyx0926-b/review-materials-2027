from __future__ import annotations

import argparse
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
    ARCECollator,
    CounterfactualPairCollator,
    CounterfactualPairs,
    Rows,
    read_jsonl,
)
from arce_release.model import build_model
from arce_release.training import arce_loss, role_swap_margin_loss


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    return value


@torch.no_grad()
def validation_auprc(model, loader, device) -> float:
    model.eval()
    labels, scores = [], []
    for batch in loader:
        output = model(move(batch, device))
        mask = batch["targets"]["core_mask"].numpy().astype(bool)
        labels.extend(batch["targets"]["y_core"].numpy()[mask].tolist())
        scores.extend(torch.sigmoid(output["core_logit"]).cpu().numpy()[mask].tolist())
    model.train()
    return float(average_precision_score(np.asarray(labels), np.asarray(scores)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("model/configs/arce.json"))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role-pairs", type=Path)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    train_config = config["training"]
    seed = int(train_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    collator = ARCECollator(
        tokenizer=tokenizer,
        max_wordpieces=int(config["max_wordpieces_per_call"]),
        max_elements=int(config["max_elements"]),
        role_budget_ratio=config["role_budget_ratio"],
    )
    train_loader = DataLoader(
        Rows(read_jsonl(args.train)),
        batch_size=int(train_config["micro_batch_size"]),
        shuffle=True,
        collate_fn=collator,
    )
    validation_loader = DataLoader(
        Rows(read_jsonl(args.validation)),
        batch_size=int(train_config["micro_batch_size"]),
        shuffle=False,
        collate_fn=collator,
    )
    pair_loader = None
    pair_iterator = None
    if args.role_pairs is not None:
        pair_loader = DataLoader(
            CounterfactualPairs(read_jsonl(args.role_pairs)),
            batch_size=int(train_config["role_swap_micro_batch_size"]),
            shuffle=True,
            collate_fn=CounterfactualPairCollator(collator),
        )
        pair_iterator = iter(pair_loader)
    model = build_model(
        config["model_name"],
        args.encoder,
        int(config["max_elements"]),
        int(config["work_dim"]),
        float(config["dropout"]),
        int(config["stream_layers"]),
        int(config["attention_heads"]),
        int(config["ffn_dim"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    max_steps = args.max_steps or int(train_config["max_steps"])
    accumulation = int(train_config["effective_batch_size"]) // int(train_config["micro_batch_size"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(max_steps * float(train_config["warmup_ratio"])),
        max_steps,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    best = (-1.0, 0)
    no_improvement = 0
    step = 0
    optimizer.zero_grad(set_to_none=True)
    while step < max_steps:
        for batch in train_loader:
            batch = move(batch, device)
            output = model(batch)
            losses = arce_loss(
                output,
                batch["targets"],
                element_weight=float(train_config["element_loss_weight"]),
                role_swap_weight=0.0,
                role_swap_margin=float(train_config["role_swap_margin"]),
            )
            total = losses["total"]
            if pair_loader is not None and step % int(train_config["role_swap_interval"]) == 0:
                try:
                    pair_batch = next(pair_iterator)
                except StopIteration:
                    pair_iterator = iter(pair_loader)
                    pair_batch = next(pair_iterator)
                pair_batch = move(pair_batch, device)
                original = model(pair_batch["original"])
                swapped = model(pair_batch["counterfactual"])
                total = total + float(train_config["role_swap_loss_weight"]) * role_swap_margin_loss(
                    original["core_logit"],
                    swapped["core_logit"],
                    float(train_config["role_swap_margin"]),
                )
            (total / accumulation).backward()
            if (step + 1) % accumulation == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % int(train_config["evaluation_interval"]) == 0:
                score = validation_auprc(model, validation_loader, device)
                if score > best[0]:
                    best = (score, step)
                    no_improvement = 0
                    torch.save({"model": model.state_dict(), "step": step, "validation_auprc": score}, args.output / "best_checkpoint.pt")
                else:
                    no_improvement += 1
                if step >= int(train_config["minimum_steps_before_early_stop"]) and no_improvement >= int(train_config["early_stop_patience"]):
                    step = max_steps
                    break
            if step >= max_steps:
                break
    (args.output / "training_summary.json").write_text(
        json.dumps({"best_validation_auprc": best[0], "best_step": best[1]}, indent=2),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
