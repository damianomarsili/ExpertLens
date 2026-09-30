"""Collect and plot paired image/text router vectors with expert prototypes."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.special import logsumexp
from sklearn.manifold import TSNE
from tqdm.auto import tqdm

from tsne_data import (
    TSNE_DATASETS,
    get_vision_samples,
    load_vision_datasets,
)
from tsne_models import (
    capture_router_probs,
    configure_processor,
    get_adapter,
    prepare_image,
)

mpl.rcParams["font.family"] = "DejaVu Sans"


def _find_moe_gates(model):
    for root in (
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "model", None),
    ):
        layers = getattr(root, "layers", None)
        if layers is None:
            continue
        gates = {}
        for index, layer in enumerate(layers):
            gate = getattr(getattr(layer, "mlp", None), "gate", None)
            if gate is None:
                gate = getattr(layer, "router", None)
            if gate is not None:
                gates[index] = gate
        if gates:
            return gates
    raise RuntimeError("Could not find decoder MoE routers")


@dataclass
class ModalityPoints:
    vectors: List[np.ndarray]
    domains: List[str]


def _gather_points(buffers):
    vectors, domains, modalities = [], [], []
    for modality in ("image", "text"):
        points = buffers[modality]
        vectors.extend(points.vectors)
        domains.extend(points.domains)
        modalities.extend([modality] * len(points.vectors))
    return np.stack(vectors), domains, modalities


def routing_vector_to_probs(vector):
    vector = np.asarray(vector, dtype=np.float64).ravel()
    if vector.size == 0:
        return vector
    if vector.min() >= -1e-8 and 0.97 <= vector.sum() <= 1.03:
        values = np.clip(vector, 0, None)
    elif abs(logsumexp(vector)) < 0.08:
        values = np.exp(vector)
    else:
        values = np.exp(vector - logsumexp(vector))
    return values / (values.sum() + 1e-12)


GRAY_BG = (0.82, 0.82, 0.82)
ROUTER_GRAY = (0.55, 0.55, 0.55)

TSNE_COLORS = {
    "breast_histopathology": "#238CC4",
    "medmnist_path": "#8AC4E8",
    "mathvista": "#E91E63",
    "mmk12": "#FFCBE1",
    "rsvqa_lr": "#E67E22",
    "rsvqa_hr": "#F8D2A0",
}
TSNE_ORDER = tuple(TSNE_COLORS)


def _isolated_tsne_domain_colors(domains):
    return {domain: to_rgb(TSNE_COLORS[domain]) for domain in domains}


def _collect_modality_router_data_adapter(
    model, processor, datasets, adapter, gate, layer
):
    """Pair image patch and text token routing vectors for each dataset."""
    buffers = {modality: ModalityPoints([], []) for modality in ("image", "text")}

    for domain in tqdm(
        sorted(TSNE_DATASETS), desc="Datasets", unit="dataset", position=0
    ):
        samples = get_vision_samples(datasets, domain, 512)
        image_count = min(30, len(samples))
        image_rows, text_rows = [], []
        patch_count = 0

        for sample in tqdm(
            samples[:image_count],
            desc=f"{domain}: images",
            unit="image",
            position=1,
            leave=False,
        ):
            image = prepare_image(sample.image)
            inputs = adapter.image_inputs(processor, image, sample.prompt)
            routed = capture_router_probs(model, gate, inputs, adapter.family)
            positions = torch.nonzero(adapter.image_mask(inputs)).flatten().tolist()
            image_rows.extend(
                routing_vector_to_probs(routed[0, position].numpy()).astype(np.float32)
                for position in positions
            )
            patch_count += len(positions)

        token_count = 0
        sample_index = 0
        with tqdm(
            total=patch_count,
            desc=f"{domain}: text tokens",
            unit="token",
            position=1,
            leave=False,
        ) as progress:
            while token_count < patch_count:
                if sample_index >= len(samples):
                    grown = get_vision_samples(datasets, domain, len(samples) + 128)
                    if len(grown) <= len(samples):
                        raise RuntimeError(
                            f"{domain}: dataset exhausted before text matched patches"
                        )
                    samples = grown
                sample = samples[sample_index]
                sample_index += 1
                inputs = adapter.text_inputs(processor, sample.prompt)
                routed = capture_router_probs(model, gate, inputs, adapter.family)
                positions = torch.nonzero(adapter.text_mask(inputs)).flatten().tolist()
                for position in positions[: patch_count - token_count]:
                    text_rows.append(
                        routing_vector_to_probs(routed[0, position].numpy()).astype(
                            np.float32
                        )
                    )
                    token_count += 1
                    progress.update(1)

        count = min(len(image_rows), len(text_rows), 1500)
        if count == 0:
            raise RuntimeError(f"{domain}: no paired image/text router vectors")
        for modality, rows in (("image", image_rows), ("text", text_rows)):
            buffers[modality].vectors.extend(rows[:count])
            buffers[modality].domains.extend([domain] * count)
    return buffers


def _axis_limits(points):
    low = points.min(axis=0)
    high = points.max(axis=0)
    pad = (high - low + 1e-9) * 0.04
    return low - pad, high + pad


def _style_axis(ax, limits, title):
    low, high = limits
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9, pad=3)


def _scatter_tokens(ax, points, modality, color, *, size, alpha, width=1, zorder=1):
    if not len(points):
        return
    kwargs = dict(
        s=size, alpha=alpha, marker="o" if modality == "image" else "x", zorder=zorder
    )
    if modality == "image":
        kwargs.update(facecolors=[color] * len(points), edgecolors="none", linewidths=0)
    else:
        kwargs.update(c=[color] * len(points), linewidths=width)
    ax.scatter(points[:, 0], points[:, 1], **kwargs)


def _scatter_prototypes(ax, prototypes, zorder):
    ax.plot(
        prototypes[:, 0],
        prototypes[:, 1],
        linestyle="none",
        marker="^",
        markersize=7.5,
        markerfacecolor="none",
        markeredgecolor="black",
        markeredgewidth=0.9,
        alpha=0.9,
        zorder=zorder,
    )


def _embed_with_prototypes(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    points = np.concatenate([vectors, np.eye(vectors.shape[1])], axis=0)
    perplexity = min(30, max(5, points.shape[0] // 10))
    perplexity = max(5, min(perplexity, points.shape[0] - 1))
    embedding = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=0,
        max_iter=1000,
    ).fit_transform(points)
    return embedding[: len(vectors)], embedding[len(vectors) :]


def plot_isolated_tsne_for_layer(buffers, domains, layer, output_dir):
    vectors, labels, modalities = _gather_points(buffers)
    if len(vectors) < 5:
        raise RuntimeError(f"Too few router vectors for layer {layer}")
    tokens, prototypes = _embed_with_prototypes(vectors)
    limits = _axis_limits(np.vstack([tokens, prototypes]))
    labels = np.asarray(labels)
    modalities = np.asarray(modalities)
    colors = _isolated_tsne_domain_colors(domains)

    rows = (len(domains) + 1) // 2
    fig = plt.figure(figsize=(16, 2.35 * (1 + rows) + 0.5))
    grid = GridSpec(
        1 + rows,
        4,
        figure=fig,
        height_ratios=[1] * (1 + rows),
        hspace=0.22,
        wspace=0.08,
    )
    joint_grid = GridSpecFromSubplotSpec(
        1,
        3,
        subplot_spec=grid[0, :],
        width_ratios=[1.5, 1, 1.5],
        wspace=0.08,
    )
    joint = fig.add_subplot(joint_grid[0, 1])
    for index, domain in enumerate(domains):
        for modality in ("image", "text"):
            mask = (labels == domain) & (modalities == modality)
            _scatter_tokens(
                joint,
                tokens[mask],
                modality,
                colors[domain],
                size=11 if modality == "image" else 16,
                alpha=0.38 if modality == "image" else 0.42,
                width=1.05,
                zorder=(2 if modality == "image" else 3) + index * 0.01,
            )
    _scatter_prototypes(joint, prototypes, 100)
    _style_axis(joint, limits, "All domains")

    for index, domain in enumerate(domains):
        for column, modality in enumerate(("image", "text")):
            ax = fig.add_subplot(grid[1 + index // 2, 2 * (index % 2) + column])
            for background in ("image", "text"):
                _scatter_tokens(
                    ax,
                    tokens[modalities == background],
                    background,
                    GRAY_BG,
                    size=11 if background == "image" else 16,
                    alpha=0.28,
                    width=0.95,
                )
            _scatter_prototypes(ax, prototypes, 50)
            highlight = (labels == domain) & (modalities == modality)
            _scatter_tokens(
                ax,
                tokens[highlight],
                modality,
                colors[domain],
                size=14 if modality == "image" else 18,
                alpha=0.62,
                width=1.15,
                zorder=60,
            )
            _style_axis(
                ax,
                limits,
                f"{domain}: {'image patches' if modality == 'image' else 'text tokens'}",
            )

    fig.subplots_adjust(left=0.03, right=0.97, top=0.96, bottom=0.03)
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"modality_joint_tsne_special_L{layer}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot router t-SNE projections.")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    adapter = get_adapter(args.model_id)
    model, processor = adapter.load(args.model_id)
    configure_processor(adapter, processor)
    gates = _find_moe_gates(model)
    if args.layer not in gates:
        parser.error(
            f"Layer {args.layer} has no MoE router; available: {sorted(gates)}"
        )
    datasets = load_vision_datasets()

    buffers = _collect_modality_router_data_adapter(
        model, processor, datasets, adapter, gates[args.layer], args.layer
    )
    plot_isolated_tsne_for_layer(buffers, list(TSNE_ORDER), args.layer, args.out_dir)


if __name__ == "__main__":
    main()
