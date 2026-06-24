# Cognitive Weight Lab

Experimental tooling for applying controlled weight perturbations to local/open language models and measuring how those edits change task performance.

This project does **not** claim that a model has ADHD, dementia, depression, or any human condition. The profiles here are engineering abstractions: reproducible changes to model weights and inference behavior that are inspired by cognitive-affective phenomena such as memory decay, distractibility, reduced initiative, or executive-control degradation.

## First Target Model

The default starter model is:

```text
Qwen/Qwen2.5-0.5B-Instruct
```

It is small enough to download, perturb, save, and benchmark locally before moving to larger models such as DeepSeek distilled models, Kimi-compatible open weights, Qwen 7B/14B, or Llama-family checkpoints.

## What This Does

- Loads a Hugging Face causal language model.
- Applies a YAML-defined weight perturbation profile.
- Saves the modified model as a new local checkpoint.
- Runs a small deterministic benchmark against baseline and modified checkpoints.

The first perturbations are intentionally simple and measurable:

- Gaussian noise added to selected tensors, scaled relative to each tensor's own standard deviation.
- Attention tensor scaling.
- MLP tensor scaling.
- Layer-local decay, allowing later layers to be weakened more strongly than earlier layers.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
```

If you have an NVIDIA GPU, install the PyTorch build appropriate for your CUDA version from the official PyTorch instructions before installing this project.

## Modify A Model

```powershell
python -m cognitive_weight_lab.perturb `
  --model Qwen/Qwen2.5-0.5B-Instruct `
  --profile profiles/adhd_like.yaml `
  --output models/qwen-0.5b-adhd-like
```

## Benchmark Baseline vs Modified

```powershell
python -m cognitive_weight_lab.benchmark `
  --models Qwen/Qwen2.5-0.5B-Instruct models/qwen-0.5b-adhd-like `
  --out results/smoke.jsonl
```

## Repo Roadmap

1. Establish baseline benchmark results for a small model.
2. Add weight perturbation profiles for specific cognitive dimensions.
3. Add profile sweeps so we can test severity curves instead of one-off edits.
4. Add real benchmark adapters: `lm-eval-harness`, HumanEval-style coding, instruction following, memory recall, and long-context retrieval.
5. Compare weight edits against prompt-only and runtime-only interventions.

## Safety And Framing

Use names like `adhd_like`, `memory_decay`, or `low_initiative` as shorthand for measurable perturbation profiles, not as claims about people or diagnoses. The goal is to study model robustness, degradation signatures, and interpretability under controlled edits.
