"""Find each MoE expert's top vocabulary tokens with a router logit lens."""

import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor

from .io import read_json, write_json

QWEN = "Qwen/Qwen3-VL-30B-A3B-Instruct"
KIMI = "moonshotai/Kimi-VL-A3B-Instruct"
TOP_K = 10


def load_model(model_id):
    processor = AutoProcessor.from_pretrained(
        model_id, trust_remote_code=model_id == KIMI
    )
    if model_id == KIMI:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        from transformers import Qwen3VLMoeForConditionalGeneration

        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.float16, device_map="auto", attn_implementation="sdpa"
        )
    return model, processor.tokenizer


def decoder_layers(model):
    for layers in (
        lambda: model.language_model.model.layers,
        lambda: model.model.language_model.layers,
        lambda: model.model.layers,
    ):
        try:
            return layers()
        except AttributeError:
            pass
    raise ValueError("Could not find decoder layers")


def router_weight(layer):
    gate = getattr(layer, "router", None)
    if gate is None:
        gate = getattr(getattr(layer, "mlp", None), "gate", None)
    if gate is None:
        return None
    for module in (gate, getattr(gate, "proj", None), getattr(gate, "wg", None)):
        weight = getattr(module, "weight", None)
        if weight is not None:
            return weight.detach()
    raise ValueError("Router has no weight matrix")


@torch.inference_mode()
def top_tokens(router, head, tokenizer, top_k):
    if router.shape[0] == head.shape[1]:
        router = router.T
    if router.shape[1] != head.shape[1]:
        raise ValueError(
            f"Incompatible router {tuple(router.shape)} and head {tuple(head.shape)}"
        )
    scores = router.to(device=head.device, dtype=torch.float32) @ head.T
    ids = scores.topk(top_k, dim=-1).indices.cpu().tolist()
    return {
        str(expert): [
            tokenizer.decode([token]).replace("\n", " ").strip() or f"<id {token}>"
            for token in row
        ]
        for expert, row in enumerate(ids)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(QWEN, KIMI))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cache = (
        read_json(args.output)
        if args.output.exists()
        else {"model": args.model, "top_k": TOP_K, "layers": {}}
    )
    if cache["model"] != args.model or cache["top_k"] != TOP_K:
        parser.error(f"Cache settings differ: {args.output}")
    if cache.get("complete"):
        return

    model, tokenizer = load_model(args.model)
    head_module = model.get_output_embeddings()
    if head_module is None:
        for root in (
            model,
            getattr(model, "language_model", None),
            getattr(getattr(model, "model", None), "language_model", None),
        ):
            head_module = getattr(root, "lm_head", None)
            if head_module is not None:
                break
    if head_module is None:
        raise ValueError("Model has no output embeddings")
    if torch.cuda.is_available():
        device = max(
            range(torch.cuda.device_count()),
            key=lambda index: torch.cuda.mem_get_info(index)[0],
        )
        device = f"cuda:{device}"
    else:
        device = "cpu"
    head = head_module.weight.detach().to(device=device, dtype=torch.float32)
    layers = decoder_layers(model)
    for index, layer in enumerate(tqdm(layers, desc="Harvesting layers", unit="layer")):
        router = router_weight(layer)
        if router is None or str(index) in cache["layers"]:
            continue
        cache["layers"][str(index)] = top_tokens(router, head, tokenizer, TOP_K)
        write_json(args.output, cache)
    if not cache["layers"]:
        raise ValueError("No MoE routers found")
    cache["complete"] = True
    write_json(args.output, cache)


if __name__ == "__main__":
    main()
