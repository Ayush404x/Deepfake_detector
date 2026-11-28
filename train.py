#!/usr/bin/env python3
"""Train an EfficientNet-B0 face classifier and evaluate it on a held-out split."""

import argparse
import csv
from pathlib import Path
import random

from sklearn.metrics import balanced_accuracy_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from detector import CLASS_TO_IDX, PREPROCESSING, build_model, get_transform
from eval import FaceImageDataset, collect_predictions, report_metrics


def read_groups(dataset, path):
    """Map every dataset-relative POSIX path to an identity or source group."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "group"}.issubset(reader.fieldnames or []):
            raise ValueError("Groups CSV must have path and group columns")
        groups = {}
        for row in reader:
            relative = (row["path"] or "").strip()
            group = (row["group"] or "").strip()
            if not relative or not group or relative in groups:
                raise ValueError(f"Invalid or duplicate group entry on line {reader.line_num}")
            groups[relative] = group
    result = []
    for image, _ in dataset.samples:
        relative = image.relative_to(dataset.root).as_posix()
        if relative not in groups:
            raise ValueError(f"Missing group for {relative}")
        result.append(groups[relative])
    return result


def split_dataset(samples, val_split, test_split, seed, group_ids=None):
    if not (val_split > 0 and test_split > 0 and val_split + test_split < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than 1")
    rng = random.Random(seed)
    classes = {label for _, label in samples}

    def split_units(units):
        units = list(units)
        if len(units) < 3:
            raise ValueError("At least three images per class (or three distinct groups) are required")
        rng.shuffle(units)
        val_count = max(1, int(len(units) * val_split))
        test_count = max(1, int(len(units) * test_split))
        # Keep at least one unit in training, even when the requested holdout
        # fractions round up to consume the entire class/group collection.
        while val_count + test_count >= len(units):
            if val_count >= test_count and val_count > 1:
                val_count -= 1
            elif test_count > 1:
                test_count -= 1
            else:
                raise ValueError("Could not reserve images for train, validation, and test splits")
        boundary = val_count + test_count
        return units[boundary:], units[:val_count], units[val_count:boundary]

    if group_ids is None:
        partitions = [[], [], []]
        for label in sorted(classes):
            indices = [index for index, (_, target) in enumerate(samples) if target == label]
            for partition, subset in zip(partitions, split_units(indices)):
                partition.extend(subset)
        if all({samples[index][1] for index in split} == classes for split in partitions):
            return partitions
        raise ValueError("Each split needs both classes. Add images or adjust the split fractions.")

    if len(group_ids) != len(samples):
        raise ValueError("Every image needs a group ID")
    grouped = {}
    for index, group_id in enumerate(group_ids):
        grouped.setdefault(group_id, []).append(index)
    if len(grouped) < 3:
        raise ValueError("At least three distinct groups are required")

    # Try reproducible group assignments and prefer the closest image-count proportions.
    best = None
    best_error = float("inf")
    targets = (1 - val_split - test_split, val_split, test_split)
    for _ in range(256):
        partitions = [[index for group in split for index in grouped[group]]
                      for split in split_units(grouped)]
        if all({samples[index][1] for index in split} == classes for split in partitions):
            error = sum(abs(len(split) / len(samples) - fraction)
                        for split, fraction in zip(partitions, targets))
            if error < best_error:
                best, best_error = partitions, error
            if error == 0:
                break
    if best is None:
        raise ValueError("Could not put both classes in every group split. Add groups or adjust fractions.")
    return best


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = FaceImageDataset(args.data_dir, get_transform(), CLASS_TO_IDX)
    group_ids = read_groups(dataset, args.groups_csv) if args.groups_csv else None
    if group_ids is None:
        counts = {label: sum(target == index for _, target in dataset.samples)
                  for label, index in CLASS_TO_IDX.items()}
        if min(counts.values()) < 3:
            raise ValueError(
                "Training needs at least 3 images in each class to create train, "
                "validation, and test splits. Found "
                f"real={counts['real']}, fake={counts['fake']}; add more labeled images."
            )
    splits = split_dataset(dataset.samples, args.val_split, args.test_split, args.seed, group_ids)
    train_loader, val_loader, test_loader = [
        DataLoader(Subset(dataset, indices), batch_size=args.batch_size, shuffle=position == 0)
        for position, indices in enumerate(splits)
    ]
    print(f"Using {device}. Images by split: train={len(splits[0])}, "
          f"validation={len(splits[1])}, test={len(splits[2])}")

    model = build_model(pretrained=True, fine_tune=True).to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable_parameters, lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    best_score = float("-inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        # Keep frozen feature blocks and their batch-norm statistics fixed.
        model.features[:7].eval()
        total_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        labels, predictions = collect_predictions(model, val_loader, device)
        score = balanced_accuracy_score(labels, predictions)
        print(f"Epoch {epoch}/{args.epochs}  loss={total_loss / len(splits[0]):.4f}  "
              f"validation balanced accuracy={score:.4f}")
        if score > best_score:
            best_score = score
            best_state = {key: tensor.detach().to("cpu", copy=True)
                          for key, tensor in model.state_dict().items()}

    model.load_state_dict(best_state)
    print("\nHeld-out test results")
    labels, predictions = collect_predictions(model, test_loader, device)
    report_metrics(labels, predictions, CLASS_TO_IDX)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = args.checkpoint_dir / "best_model.pth"
    torch.save({
        "model_state_dict": best_state,
        "class_to_idx": CLASS_TO_IDX,
        "preprocessing": PREPROCESSING,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "val_split": args.val_split,
            "test_split": args.test_split,
            "seed": args.seed,
            "image_count": len(dataset),
            "grouped_split": group_ids is not None,
            "fine_tuned_feature_blocks": 2,
            "best_validation_balanced_accuracy": float(best_score),
        },
    }, path)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups-csv", type=Path, help="CSV with dataset-relative path and source group")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 0 < args.lr < float("inf"):
        parser.error("Epochs, batch size, and learning rate must be positive and finite")
    try:
        train(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
