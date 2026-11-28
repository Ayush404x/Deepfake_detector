#!/usr/bin/env python3
"""Evaluate a checkpoint on a separate labeled face image collection."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from detector import Detector, IMAGE_FORMATS, IMAGE_SUFFIXES, prepare_image


class FaceImageDataset(Dataset):
    """Read labeled face images from real/ and fake/ under a common root."""

    def __init__(self, root, transform, class_to_idx):
        self.root = Path(root)
        self.transform = transform
        self.samples = []
        for label, index in class_to_idx.items():
            paths = sorted((self.root / label).glob("*"))
            images = [(path, index) for path in paths
                      if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
            if not images:
                raise ValueError(f"No supported images under {self.root / label}")
            self.samples.extend(images)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                if image.format not in IMAGE_FORMATS:
                    raise ValueError(f"Unsupported format {image.format}")
                rgb = prepare_image(image)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Cannot read image {path}: {exc}") from exc
        return self.transform(rgb), label


@torch.inference_mode()
def collect_predictions(model, loader, device):
    model.eval()
    labels, predictions = [], []
    for images, targets in loader:
        labels.extend(targets.tolist())
        predictions.extend(model(images.to(device)).argmax(dim=1).tolist())
    return labels, predictions


def report_metrics(labels, predictions, class_to_idx):
    ordered_labels = ["real", "fake"]
    indices = [class_to_idx[label] for label in ordered_labels]
    print(f"Balanced accuracy: {balanced_accuracy_score(labels, predictions):.4f}")
    print("Confusion matrix (rows: actual, columns: predicted, order: real, fake)")
    print(confusion_matrix(labels, predictions, labels=indices))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=indices, zero_division=0
    )
    for label, p, r, f, n in zip(ordered_labels, precision, recall, f1, support):
        print(f"{label.title():4s}  precision={p:.4f}  recall={r:.4f}  F1={f:.4f}  support={n}")
    counts = [predictions.count(index) for index in indices]
    print(f"Predictions: Real={counts[0]}, Fake={counts[1]}")
    if max(counts) == len(predictions):
        print("Warning: the model predicted the same label for every image.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="Separate labeled evaluation dataset")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, help="Override legacy sidecar directory")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    directory = args.checkpoint_dir
    try:
        preproc = directory / "preprocessing_settings.pth" if directory else None
        mapping = directory / "class_mapping.pth" if directory else None
        detector = Detector(args.model_path,
                            preproc if preproc and preproc.is_file() else None,
                            mapping if mapping and mapping.is_file() else None)
        dataset = FaceImageDataset(args.data_dir, detector.transform, detector.class_to_idx)
        if detector.demo_checkpoint:
            print("Demo checkpoint records zero training images. Results are diagnostic only.")
        labels, predictions = collect_predictions(
            detector.model, DataLoader(dataset, batch_size=args.batch_size), "cpu"
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    report_metrics(labels, predictions, detector.class_to_idx)


if __name__ == "__main__":
    main()
