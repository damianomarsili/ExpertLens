"""Model inputs and router probabilities for the t-SNE projection."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

import torch
from PIL import Image

KIMI_IMAGE_TOKEN = 163605


@dataclass(frozen=True)
class Adapter:
    family: str
    load: Callable
    image_inputs: Callable
    text_inputs: Callable
    image_mask: Callable
    text_mask: Callable


def _chat_inputs(processor, prompt, image=None):
    content = [] if image is None else [{"type": "image", "image": image}]
    content.append({"type": "text", "text": prompt})
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    kwargs = dict(
        text=text,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
        padding=False,
        text_kwargs={"return_mm_token_type_ids": True},
    )
    if image is not None:
        kwargs["images"] = image
    try:
        inputs = processor(**kwargs)
    except TypeError:
        kwargs.pop("text_kwargs")
        inputs = processor(**kwargs)
    inputs.pop("token_type_ids", None)
    if "mm_token_type_ids" not in inputs:
        inputs["mm_token_type_ids"] = torch.zeros_like(inputs["input_ids"])
    return inputs


def _load_qwen(model_id):
    from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto", attn_implementation="sdpa"
    )
    return model, processor


def _load_kimi(model_id):
    from transformers import AutoModelForCausalLM, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    return model, processor


def _load_gemma(model_id):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.float16, device_map="auto", attn_implementation="sdpa"
    )
    return model, processor


def _kimi_inputs(processor, prompt, image=None):
    content = [] if image is None else [{"type": "image", "image": image}]
    content.append({"type": "text", "text": prompt})
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    kwargs = dict(
        text=[text], return_tensors="pt", padding=True, truncation=True, max_length=2048
    )
    if image is not None:
        kwargs["images"] = [image]
    inputs = processor(**kwargs)
    inputs.pop("token_type_ids", None)
    if image is not None and int(inputs["input_ids"].eq(KIMI_IMAGE_TOKEN).sum()) <= 1:
        raise RuntimeError("Kimi image placeholder was not expanded into vision tokens")
    return inputs


def _token_types(inputs):
    values = inputs["mm_token_type_ids"].detach().cpu()
    return values[0] if values.ndim == 2 else values


def _qwen_image_mask(inputs):
    return _token_types(inputs).eq(1)


def _gemma_image_mask(inputs):
    values = _token_types(inputs)
    return values.eq(1) | values.eq(2)


def _kimi_image_mask(inputs):
    values = inputs["input_ids"].detach().cpu()
    return (values[0] if values.ndim == 2 else values).eq(KIMI_IMAGE_TOKEN)


def _gemma_image_inputs(processor, image, prompt):
    inputs = _chat_inputs(processor, prompt, image)
    if not bool(_gemma_image_mask(inputs).any()):
        raise RuntimeError("Gemma processor returned no vision tokens")
    return inputs


def _qwen_probs(output, hidden):
    if hidden.ndim != 2:
        return None
    values = output if isinstance(output, torch.Tensor) else output[0]
    values = values.reshape(hidden.shape[0], -1).detach().float()
    row_sum = values.sum(dim=-1, keepdim=True)
    if bool((values >= -1e-7).all() and ((row_sum - 1).abs() < 0.12).all()):
        probs = values
    elif bool((torch.logsumexp(values, dim=-1).abs() < 0.08).all()):
        probs = values.exp()
    else:
        probs = values.softmax(dim=-1)
    return probs.unsqueeze(0).cpu()


def _kimi_probs(output, hidden, gate):
    if not isinstance(output, (tuple, list)) or len(output) < 2:
        return None
    indices, weights = output[:2]
    if not isinstance(indices, torch.Tensor) or not isinstance(weights, torch.Tensor):
        return None
    if indices.shape != weights.shape or hidden.ndim not in (2, 3):
        return None
    token_count = hidden.numel() // hidden.shape[-1]
    indices = indices.detach().reshape(token_count, -1).long()
    weights = weights.detach().reshape(token_count, -1).float()
    experts = gate.weight.shape[0]
    dense = torch.zeros(
        (token_count, experts), device=weights.device, dtype=torch.float32
    )
    valid = (indices >= 0) & (indices < experts)
    dense.scatter_add_(1, indices.clamp(0, experts - 1), weights * valid.float())
    dense /= dense.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return dense.unsqueeze(0).cpu()


def _gemma_probs(output, hidden):
    if not isinstance(output, (tuple, list)) or not output:
        return None
    values = output[0]
    if not isinstance(values, torch.Tensor) or hidden.ndim not in (2, 3):
        return None
    token_count = hidden.numel() // hidden.shape[-1]
    return values.reshape(1, token_count, -1).detach().float().cpu()


ADAPTERS = {
    "qwen": Adapter(
        "qwen3_vl",
        _load_qwen,
        lambda p, i, t: _chat_inputs(p, t, i),
        lambda p, t: _chat_inputs(p, t),
        _qwen_image_mask,
        lambda x: ~_qwen_image_mask(x),
    ),
    "kimi": Adapter(
        "kimi_vl",
        _load_kimi,
        lambda p, i, t: _kimi_inputs(p, t, i),
        lambda p, t: _kimi_inputs(p, t),
        _kimi_image_mask,
        lambda x: ~_kimi_image_mask(x),
    ),
    "gemma": Adapter(
        "gemma4",
        _load_gemma,
        _gemma_image_inputs,
        lambda p, t: _chat_inputs(p, t),
        _gemma_image_mask,
        lambda x: ~_gemma_image_mask(x),
    ),
}


def get_adapter(model_id):
    for family, adapter in ADAPTERS.items():
        if family in model_id.lower():
            return adapter
    raise ValueError(f"Unsupported model: {model_id}")


def prepare_image(image):
    width, height = image.size
    edge = min(width, height)
    if edge >= 224:
        return image
    scale = 224 / edge
    return image.resize(
        (round(width * scale), round(height * scale)), Image.Resampling.LANCZOS
    )


def configure_processor(adapter, processor):
    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        return
    if adapter.family == "qwen3_vl":
        max_pixels = 512 * 28 * 28
        size = getattr(image_processor, "size", None)
        image_processor.size = {
            **(size if isinstance(size, Mapping) else {}),
            "longest_edge": max_pixels,
        }
        if hasattr(image_processor, "max_pixels"):
            image_processor.max_pixels = max_pixels
        minimum = getattr(image_processor, "min_pixels", None)
        if minimum is not None and minimum > max_pixels:
            image_processor.min_pixels = max_pixels // 4
    elif adapter.family == "kimi_vl":
        image_processor.in_token_limit = 1024
    else:
        image_processor.max_soft_tokens = 280


def capture_router_probs(model, gate, inputs, family):
    """Capture the selected gate's output during one model forward pass."""
    result = None

    def hook(_, args, output):
        nonlocal result
        hidden = args[0]
        if family == "qwen3_vl":
            result = _qwen_probs(output, hidden)
        elif family == "kimi_vl":
            result = _kimi_probs(output, hidden, gate)
        else:
            result = _gemma_probs(output, hidden)

    handle = gate.register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(**inputs.to(model.device))
    finally:
        handle.remove()
    if result is None:
        raise RuntimeError("Router hook returned no token probabilities")
    return result
