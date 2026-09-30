"""Hugging Face datasets used in the t-SNE plots."""

from dataclasses import dataclass
from itertools import islice

import numpy as np
from PIL import Image

TSNE_DATASETS = {
    "breast_histopathology": (
        "dbzadnen/breast-histopathology-images",
        "test",
        "image",
        "Does the scan show Invasive Ductal Carcinoma (IDC)?",
    ),
    "medmnist_path": (
        "danjacobellis/pathmnist_224",
        "test",
        "image",
        "What is pictured in this histological slide?",
    ),
    "mathvista": ("AI4Math/MathVista", "testmini", "decoded_image", "question"),
    "mmk12": ("FanqingM/MMK12", "test", "image", "question"),
    "rsvqa_lr": ("dmarsili/RSVQA-LR-2k", "validation", "image", "question"),
    "rsvqa_hr": ("dmarsili/RSVQA-HR-2k", "validation", "image", "question"),
}


@dataclass(frozen=True)
class VisionSample:
    image: Image.Image
    prompt: str


def _rgb_image(value):
    if isinstance(value, np.ndarray):
        if value.ndim == 3 and value.shape[-1] == 1:
            value = value[..., 0]
        value = Image.fromarray(value)
    if not isinstance(value, Image.Image):
        raise TypeError(f"Expected a decoded image, got {type(value).__name__}")
    if value.mode in ("RGBA", "LA") or (
        value.mode == "P" and "transparency" in value.info
    ):
        rgba = value.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        value = Image.alpha_composite(canvas, rgba)
    return value.convert("RGB")


def load_vision_datasets():
    from datasets import load_dataset

    return {
        domain: load_dataset(
            path, "default" if domain == "mathvista" else None, split=split
        )
        for domain, (path, split, _, _) in TSNE_DATASETS.items()
    }


def get_vision_samples(datasets, domain, count):
    _, _, image_key, prompt_source = TSNE_DATASETS[domain]
    rows = islice(datasets[domain], count)
    return [
        VisionSample(
            _rgb_image(row[image_key]),
            str(
                row["question"] if prompt_source == "question" else prompt_source
            ).strip(),
        )
        for row in rows
    ]
