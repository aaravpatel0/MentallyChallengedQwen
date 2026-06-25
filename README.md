# Cognitive Weight Lab

Experimental tooling for applying controlled weight perturbations to local/open language models and measuring how those edits change task performance.

This project does **not** claim that a model has ADHD, dementia, depression, or any human condition. The profiles here are engineering abstractions: reproducible changes to model weights and inference behavior that are inspired by cognitive-affective phenomena such as memory decay, distractibility, reduced initiative, or executive-control degradation.

## Recommended Target Model

For real experiments on a 16 GB GPU, start with:

```text
Qwen/Qwen2.5-3B-Instruct
```

It is strong enough to show interesting behavior shifts, but still small enough to run and save locally on the target machine. Use the smaller starter model when you want fast smoke tests. A larger next target is `Qwen/Qwen3-4B-Instruct-2507`, but the 3B model is the better first serious benchmark because the checkpoint is smaller and easier to iterate on.

Second active target:

```text
deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
```

This model is smaller and faster than Qwen2.5-3B, making it useful for category
hunting. The first DeepSeek run found category-specific gains on PIQA and
OpenBookQA after ADHD-like perturbation plus supervised LoRA tuning. A later
ARC-Challenge LoRA refinement became the best DeepSeek category-general variant,
winning ARC-Challenge, HellaSwag normalized accuracy, and WinoGrande among the
tested DeepSeek checkpoints.

The main experimental line remains Qwen2.5-3B. Current Qwen trait-seed ARC
results show ADHD-like as the best raw-accuracy seed and mania-like as the best
normalized-accuracy seed after the same official ARC-Challenge LoRA refinement.
Expanded official-task runs now show different trait winners by skill:
ADHD-like for ARC raw science reasoning, mania-like for ARC normalized
confidence, OCD-like for PIQA raw physical commonsense, autism-like for PIQA
normalized confidence, and autism/OCD-like for OpenBookQA science QA.

Run the reproducible Qwen trait-refinement matrix with:

```powershell
$env:CWL_QWEN_TRAIT_PROFILES = "adhd_like,autism_like,ocd_like,anxiety_like,dyslexia_like,mania_like"
$env:CWL_QWEN_TRAIT_TASKS = "arc_challenge"
.\scripts\run_qwen_trait_refinement_matrix.ps1
```

## Small Smoke-Test Model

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
- Attention tensor scaling, including separate query/key focus and value/output context paths.
- MLP tensor scaling, including separate gate/up associative paths and down-projection consolidation paths.
- Optional embedding, output-head, and normalization scaling for language precision or stability effects.
- Layer-local decay, allowing later layers to be weakened more strongly than earlier layers.

Profiles can include both damped and boosted weight groups. That lets an
experiment model tradeoffs, such as stronger detail tracking with weaker
pragmatic flexibility, or stronger associative fluency with weaker inhibition.
The `expected_strengths` and `expected_tradeoffs` fields are hypotheses for
benchmark analysis, not clinical claims.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e .
```

If you have an NVIDIA GPU, install the PyTorch build appropriate for your CUDA version from the official PyTorch instructions before installing this project.

## Modify The Recommended Model

```powershell
python -m cognitive_weight_lab.perturb `
  --model Qwen/Qwen2.5-3B-Instruct `
  --profile profiles/adhd_like.yaml `
  --severity 1.0 `
  --output models/qwen2.5-3b-adhd-like
```

Use `--severity` to scale the profile up or down. For example, `--severity 3.0` triples the noise and scaling deviation from the original profile.

## Benchmark The Recommended Model

```powershell
python -m cognitive_weight_lab.benchmark `
  --models Qwen/Qwen2.5-3B-Instruct models/qwen2.5-3b-adhd-like `
  --suite smoke `
  --out results/qwen2.5-3b-smoke.jsonl
```

Use `--suite challenge` for a slightly harder set of exact-answer tasks.

## Run The Disorder-Inspired Matrix

This creates one edited checkpoint per profile, then benchmarks all variants against the same base model:

```powershell
.\scripts\run_disorder_matrix.ps1
```

The default matrix severity is `2.0`. Override it with:

```powershell
$env:CWL_SEVERITY = "3.0"
.\scripts\run_disorder_matrix.ps1
```

Current matrix profiles:

- `profiles/adhd_like.yaml`: attention noise and late-layer instability.
- `profiles/anxiety_like.yaml`: mild attention jitter and conservative damping.
- `profiles/autism_like.yaml`: attention sharpening and literalness/rigidity probe.
- `profiles/dementia_like.yaml`: stronger late-layer decay and attention dampening.
- `profiles/depression_like.yaml`: dampened MLP pathways and mild late-layer decay.
- `profiles/dyslexia_like.yaml`: language-pathway noise for letter/lexical manipulation.
- `profiles/insomnia_like.yaml`: broad low-grade noise and late-layer fatigue.
- `profiles/mania_like.yaml`: amplified MLP pathways and attention jitter.
- `profiles/ocd_like.yaml`: low-noise over-stabilization and rigidity probe.
- `profiles/panic_like.yaml`: strong attention jitter and immediate instability.
- `profiles/ptsd_like.yaml`: attention noise and late-layer context instability.
- `profiles/schizophrenia_like.yaml`: stronger semantic/attention noise and drift.
- `profiles/substance_impairment_like.yaml`: broad generalized degradation.

Outputs:

- `results/disorder-smoke-s<severity>.jsonl`
- `results/disorder-challenge-s<severity>.jsonl`
- `results/disorder-cognitive-s<severity>.jsonl`
- `results/disorder-traits-s<severity>.jsonl`
- `results/disorder-summary-s<severity>.csv`
- `results/disorder-comparison-s<severity>.csv`

Generate committed SVG charts from a completed matrix:

```powershell
python scripts\generate_benchmark_graphs.py
```

The current chart set is in `docs/benchmark-graphs/`.

Run a focused optimization sweep over selected profiles and severities:

```powershell
$env:CWL_OPT_PROFILES = "profiles/dyslexia_like.yaml,profiles/ocd_like.yaml,profiles/adhd_like.yaml"
$env:CWL_OPT_SEVERITIES = "0.75,1.25"
$env:CWL_OPT_SUITES = "traits,cognitive,challenge"
$env:CWL_OPT_RUN_ID = "focused-dyslexia-ocd-adhd"
.\scripts\optimize_category_profiles.ps1
```

The current best focused candidate is `adhd_like` at severity `0.75`.

Train a lightweight LoRA adapter on the official OpenBookQA train split and
merge it back into a local checkpoint:

```powershell
python scripts\train_openbookqa_lora.py `
  --base-model models/official-seed-sweep/qwen2.5-3b-adhd-like-s0_5-seed200 `
  --output models/official-tuned/qwen2.5-3b-adhd-s0_5-seed200-openbookqa-lora-r4 `
  --max-steps 4000 `
  --grad-accum 8 `
  --lr 2e-4 `
  --lora-r 4 `
  --simple-targets
```

This produced the first meaningful official benchmark gain: OpenBookQA
validation `acc` improved from `0.332` to `0.400`.

Train the same ADHD-like seed checkpoint on the official PIQA train split:

```powershell
python scripts\train_piqa_lora.py `
  --base-model models/official-seed-sweep/qwen2.5-3b-adhd-like-s0_5-seed200 `
  --output models/official-tuned/qwen2.5-3b-adhd-s0_5-seed200-piqa-lora-r4 `
  --max-steps 4000 `
  --grad-accum 8 `
  --lr 2e-4 `
  --lora-r 4
```

This produced a second meaningful official benchmark gain: PIQA validation
`acc_norm` improved from `0.7356` to `0.7905`.

Train on the official ARC-Challenge train split:

```powershell
python scripts\train_arc_lora.py `
  --base-model models/official-seed-sweep/qwen2.5-3b-adhd-like-s0_5-seed200 `
  --output models/official-tuned/qwen2.5-3b-adhd-s0_5-seed200-arc-challenge-lora-r4 `
  --subset ARC-Challenge `
  --max-steps 4000 `
  --grad-accum 8 `
  --lr 2e-4 `
  --lora-r 4
```

This produced the largest official gain so far: ARC-Challenge validation `acc`
improved from `0.4275` to `0.5700`.

DeepSeek 1.5B category-specific run:

```powershell
python -m cognitive_weight_lab.perturb `
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B `
  --profile profiles/adhd_like.yaml `
  --severity 0.5 `
  --output models/deepseek-r1-distill-qwen-1_5b-adhd-like-s0_5 `
  --dtype float16

python scripts\train_openbookqa_lora.py `
  --base-model models/deepseek-r1-distill-qwen-1_5b-adhd-like-s0_5 `
  --output models/official-tuned/deepseek-r1-distill-qwen-1_5b-adhd-s0_5-openbookqa-lora-r4 `
  --max-steps 4000 `
  --grad-accum 8 `
  --lr 2e-4 `
  --lora-r 4 `
  --simple-targets
```

DeepSeek OpenBookQA validation `acc` improved from `0.184` to `0.248`;
PIQA `acc` improved from `0.6496` to `0.6697`.

## Run Standard LM Benchmarks

This uses EleutherAI `lm-evaluation-harness` on CUDA:

```powershell
.\scripts\run_official_lm_eval.ps1
```

Defaults:

- Model: `Qwen/Qwen2.5-3B-Instruct`
- Tasks: `hellaswag,arc_challenge,winogrande`
- Device: `cuda:0`

The default task set is the quick full-run set that completed on an RTX 5070 Ti.
Larger generative/math suites such as `gsm8k` and full `mmlu` should be run as
separate jobs because they can take much longer.

Useful overrides:

```powershell
$env:CWL_EVAL_MODEL = "models/qwen2.5-3b-dyslexia-like-s2_0"
$env:CWL_EVAL_TASKS = "gsm8k,hellaswag"
$env:CWL_EVAL_LIMIT = "100"
$env:CWL_EVAL_OUT = "results/official-lm-eval-dyslexia"
.\scripts\run_official_lm_eval.ps1
```

## Modify A Smoke-Test Model

```powershell
python -m cognitive_weight_lab.perturb `
  --model Qwen/Qwen2.5-0.5B-Instruct `
  --profile profiles/adhd_like.yaml `
  --output models/qwen-0.5b-adhd-like
```

## Benchmark Smoke-Test Baseline vs Modified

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
