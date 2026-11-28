"""Shared EfficientNet architecture, image preprocessing, and checkpoint loading."""

from pathlib import Path

import torch
from PIL import ImageOps
from torch import nn
from torchvision import models, transforms

CLASS_TO_IDX = {"real": 0, "fake": 1}
PREPROCESSING = {
    "image_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def build_model(*, pretrained=False, fine_tune=False):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.features.requires_grad_(False)
    if fine_tune:
        # Deepfake artifacts are often subtle and domain-specific. Let the
        # final feature blocks adapt while retaining the generic ImageNet
        # features in the earlier layers.
        model.features[-2:].requires_grad_(True)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(model.classifier[1].in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256, len(CLASS_TO_IDX)),
    )
    return model


def get_transform(settings=PREPROCESSING):
    size = settings["image_size"]
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=settings["mean"], std=settings["std"]),
    ])


def prepare_image(image):
    return ImageOps.exif_transpose(image).convert("RGB")


class Detector:
    def __init__(self, model_path, preproc_path=None, class_mapping_path=None):
        model_path = Path(model_path)
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)

        def metadata(key, override, filename, default):
            if override is not None:
                return torch.load(override, map_location="cpu", weights_only=True)
            if key in checkpoint:
                return checkpoint[key]
            if key == "preprocessing" and "image_size" in checkpoint.get("config", {}):
                return checkpoint["config"]
            sidecar = model_path.with_name(filename)
            if sidecar.is_file():
                return torch.load(sidecar, map_location="cpu", weights_only=True)
            return default

        self.class_to_idx = metadata("class_to_idx", class_mapping_path,
                                     "class_mapping.pth", CLASS_TO_IDX)
        if set(self.class_to_idx) != set(CLASS_TO_IDX) or set(self.class_to_idx.values()) != {0, 1}:
            raise ValueError("Checkpoint must map real and fake to distinct indices 0 and 1")
        self.idx_to_class = {idx: label for label, idx in self.class_to_idx.items()}
        settings = metadata("preprocessing", preproc_path,
                            "preprocessing_settings.pth", PREPROCESSING)
        self.transform = get_transform(settings)
        self.demo_checkpoint = checkpoint.get("config", {}).get("image_count") == 0
        self.model = build_model()
        self.model.load_state_dict(checkpoint.get("model_state_dict", checkpoint))
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image):
        batch = self.transform(prepare_image(image)).unsqueeze(0)
        index = self.model(batch).argmax(dim=1).item()
        return self.idx_to_class[index].title()
