"""Classify harvested expert tokens and write per-domain scores."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLMoeForConditionalGeneration

from .harvest import KIMI, QWEN
from .io import read_json, write_json

DOMAINS = ("medicine", "remotesensing", "math")
BATCH_SIZE = 8
SCORE_THRESHOLD = 0.9


def prompt_text(path):
    return path.read_text(encoding="utf-8").strip()


def user_message(template, batch):
    if "Experts:" not in template:
        raise ValueError("User prompt must contain 'Experts:'")
    prefix = template.split("Experts:", 1)[0]
    lines = [
        f"  expert_id={expert} tokens={json.dumps(tokens, ensure_ascii=False)}"
        for expert, tokens in batch
    ]
    return prefix + "Experts:\n" + "\n".join(lines)


def parse_response(raw, batch):
    decoder = json.JSONDecoder()
    objects = []
    for offset, char in enumerate(raw):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(raw, offset)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            objects.append(candidate)

    payload = next((obj for obj in objects if isinstance(obj.get("items"), list)), None)
    items = payload["items"] if payload is not None else objects
    if not objects:
        raise ValueError(f"No JSON items in classifier response: {raw[:200]!r}")

    expected = dict(batch)
    labels = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            expert = int(item.get("expert_id", item.get("id")))
        except (TypeError, ValueError):
            continue
        token_labels = item.get("labels")
        if expert not in expected or not isinstance(token_labels, list):
            continue
        normalized = []
        for tags in token_labels[: len(expected[expert])]:
            values = tags if isinstance(tags, list) else [tags]
            normalized.append(
                list(
                    dict.fromkeys(
                        tag.strip().lower()
                        for tag in values
                        if isinstance(tag, str) and tag.strip().lower() in DOMAINS
                    )
                )
            )
        normalized.extend([[] for _ in range(len(expected[expert]) - len(normalized))])
        labels[expert] = normalized
    missing = sorted(set(expected) - set(labels))
    if missing:
        raise ValueError(f"Classification JSON missing expert_id(s) {missing}")
    return labels


@torch.inference_mode()
def classify_batch(model, processor, system, template, batch):
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {
            "role": "user",
            "content": [{"type": "text", "text": user_message(template, batch)}],
        },
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        truncation=True,
        max_length=16384,
    )
    inputs.pop("token_type_ids", None)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id
    output = model.generate(
        **inputs, max_new_tokens=2048, do_sample=False, pad_token_id=pad_id
    )
    raw = processor.batch_decode(
        output[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )[0]
    return parse_response(raw, batch)


def classify_with_retry(model, processor, system, template, batch):
    for _ in range(3):
        try:
            return classify_batch(model, processor, system, template, batch)
        except Exception as exc:
            last_error = exc

    if len(batch) > 1 and "missing expert_id" in str(last_error):
        midpoint = len(batch) // 2
        return {
            **classify_with_retry(model, processor, system, template, batch[:midpoint]),
            **classify_with_retry(model, processor, system, template, batch[midpoint:]),
        }
    raise RuntimeError(
        f"Classification failed after retries: {last_error}"
    ) from last_error


def write_results(out_dir, harvest, labels, classifier, prompt_hash):
    layers = harvest["layers"]
    scores = {}
    selected = {domain: {} for domain in DOMAINS}
    for layer, experts in layers.items():
        scores[layer] = {}
        for domain in DOMAINS:
            selected[domain][layer] = []
        for expert, tokens in experts.items():
            tags = labels[layer][expert]
            values = {
                domain: round(
                    sum(domain in token_tags for token_tags in tags) / len(tokens), 4
                )
                for domain in DOMAINS
            }
            scores[layer][expert] = values
            for domain, value in values.items():
                if value >= SCORE_THRESHOLD:
                    selected[domain][layer].append(int(expert))
    meta = {
        "method": "expertlens_router_logit_lens",
        "model_id": harvest["model"],
        "classifier_model": classifier,
        "lens_top_k": harvest["top_k"],
        "score_threshold": SCORE_THRESHOLD,
        "prompt_sha256": prompt_hash,
    }
    write_json(out_dir / "scores.json", {**meta, "layers": scores})
    for domain in DOMAINS:
        for expert_ids in selected[domain].values():
            expert_ids.sort()
        write_json(
            out_dir / "manifests" / f"{domain}.json",
            {
                **meta,
                "domain": domain,
                "layers": selected[domain],
                "experts_total": sum(map(len, selected[domain].values())),
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harvest", type=Path, required=True)
    parser.add_argument("--classifier", choices=(QWEN,), required=True)
    parser.add_argument("--system-prompt", type=Path, required=True)
    parser.add_argument("--user-prompt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    harvest = read_json(args.harvest)
    if harvest["model"] not in (QWEN, KIMI):
        parser.error("Unsupported target model in harvest")
    system, template = prompt_text(args.system_prompt), prompt_text(args.user_prompt)
    user_message(template, [])
    prompt_hash = hashlib.sha256((system + "\0" + template).encode()).hexdigest()
    cache_path = args.output_dir / f"labels_{prompt_hash[:12]}.json"
    identity = {
        "target_model": harvest["model"],
        "classifier_model": args.classifier,
        "top_k": harvest["top_k"],
        "prompt_sha256": prompt_hash,
    }
    cache = read_json(cache_path) if cache_path.exists() else {**identity, "layers": {}}
    if any(cache.get(key) != value for key, value in identity.items()):
        parser.error(f"Labels cache settings differ: {cache_path}")

    pending = {
        layer: [
            (int(expert), tokens)
            for expert, tokens in experts.items()
            if len(cache["layers"].get(layer, {}).get(expert, [])) != len(tokens)
        ]
        for layer, experts in harvest["layers"].items()
    }
    remaining = sum(map(len, pending.values()))
    if remaining:
        processor = AutoProcessor.from_pretrained(args.classifier)
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            args.classifier,
            dtype=torch.float16,
            device_map="auto",
            attn_implementation="sdpa",
        )
        with tqdm(
            total=remaining, desc="Classifying experts", unit="expert"
        ) as progress:
            for layer, experts in pending.items():
                for start in range(0, len(experts), BATCH_SIZE):
                    chunk = experts[start : start + BATCH_SIZE]
                    result = classify_with_retry(
                        model, processor, system, template, chunk
                    )
                    cache["layers"].setdefault(layer, {}).update(
                        {str(k): v for k, v in result.items()}
                    )
                    write_json(cache_path, cache)
                    progress.update(len(chunk))
    write_results(
        args.output_dir, harvest, cache["layers"], args.classifier, prompt_hash
    )


if __name__ == "__main__":
    main()
