# ExpertLens - Harnessing Domain Specialists in Multimodal Mixture-of-Experts for Efficient Adaptation

This is the code for the paper: [Harnessing Domain Specialists in Multimodal Mixture-of-Experts for Efficient Adaptation](https://glab-caltech.github.io/expertlens) by [Damiano Marsili*](https://damianomarsili.github.io/), [Raphi Kang*](https://www.raphikang.com/), [Aditya Mehta](https://aditya-mehta1.github.io/), [Pietro Perona](https://www.vision.caltech.edu/), and [Georgia Gkioxari](https://georgiagkioxari.com/).


<div align="center">
  <a href="https://arxiv.org/abs/2610.02123"><img src='https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white' alt='arXiv'></a>
  <a href='https://glab-caltech.github.io/expertlens/'><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
  <a href='https://huggingface.co/collections/glab-caltech/expertlens'><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-purple'></a>
</div>

## 🚀 Quickstart
Clone the repo:
```bash
git clone --recurse-submodules https://github.com/damianomarsili/ExpertLens.git
```

We use `uv` to manage all dependencies. If your system does not have `uv`, install it via:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Each of the provided scripts manage their own `uv` environments due to conflicting package versions (e.g. between Qwen and Kimi models).

## Visualizing Domain Specialization
We provide code for reproducing the domain-specialization t-SNE visualizations featured in our paper (Figure 2, also shown below).

![image](docs/MoE_tsne.png)

To produce the above visualization for a given model (`Qwen/Qwen3-VL-30B-A3B-Instruct`, `moonshotai/Kimi-VL-A3B-Instruct`, or `google/gemma-4-26B-A4B-it`) at a given layer (e.g., `L = 18`), you can run the following script:

```bash
bash scripts/plot_tsne.sh Qwen/Qwen3-VL-30B-A3B-Instruct 18
```
Figures are saved by default under `outputs/figures/`.

## ExpertLens Classification
We provide code for identifying domain-specific experts using our method, ExpertLens. The script takes two models as parameters: the first model is the target model whose experts you wish to classify; the second is the LLM used as a classifier for the decoded logits. For more details, please refer to our paper.

```bash
bash scripts/classify_experts.sh Qwen/Qwen3-VL-30B-A3B-Instruct Qwen/Qwen3-VL-30B-A3B-Instruct          # e.g. to use Qwen3 to classify itself
bash scripts/classify_experts.sh moonshotai/Kimi-VL-A3B-Instruct Qwen/Qwen3-VL-30B-A3B-Instruct         # e.g. to use Qwen3 to classify decoded Kimi experts.
```
Scores and selected-expert manifests are saved under `outputs/classification/`.

⚠️ Note: this script requires loading a multimodal MoE in to memory and running a series of forward passes. When tested on our system, `Qwen3-VL-30B-A3B-Instruct` requires around 65GB of VRAM.


## Selective Adaptation with ExpertLens
We provide scripts for selective adaptation using the domain-specialized experts identified using ExpertLens. For additional details, please refer to our paper. We build on top of [verl](https://github.com/verl-project/verl) for post-training. Training takes three arguments: the base model to train, the ExpertLens classification manifest, and your desired RUN_ID. For example:

```bash
bash scripts/train_selective.sh Qwen/Qwen3-VL-30B-A3B-Instruct outputs/classification/qwen/manifests expertlens_qwen3
```

By default, checkpoints save under `outputs/checkpoints/expertlens_training/RUN_ID`. Each stage has its own folder: `01-math`, `02-med`, and `03-remotesensing`.

## 📊 Evaluations
We use [LMMs-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for all evaluations. We provide utilities for running evaluations on all saved checkpoints in a training run with:

```bash
bash scripts/eval_checkpoints.sh path/to/checkpoint/root/
```
The above script will discover model checkpoints under the provided root and schedule evaluation jobs on all available GPUs. To limit the GPUs used, you can set the `EVAL_GPUS` flag. For example:

```bash
bash scripts/eval_checkpoints.sh EVAL_GPUS=0,1 outputs/checkpoints/expertlens_training/
```

Additionally, we provide a utility for evaluating a single model checkpoint:
```bash
bash scripts/eval_single.sh path/to/checkpoint/
```

In both cases, results are saved under `outputs/evals/`. 

## 📚 Citation
If you found our work useful, please consider citing:
```bibtex
@article{marsili2026expertlens,
  title   = {Harnessing Domain Specialists in Multimodal Mixture-of-Experts for Efficient Adaptation},
  author  = {Marsili, Damiano and Kang, Raphi and Mehta, Aditya and Perona, Pietro and Gkioxari, Georgia},
  journal = {arXiv preprint arXiv:2610.02123},
  year    = {2026}
}
```
