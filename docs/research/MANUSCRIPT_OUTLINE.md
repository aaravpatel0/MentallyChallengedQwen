# Manuscript Outline

## Working Title

MentallyChallenged Qwen: Trait-Inspired Weight Perturbations And Skill
Specialization In Local Language Models

## Abstract Skeleton

This study evaluates whether structured, trait-inspired weight perturbations can
alter the benchmark skill profile of a local instruction-tuned language model.
Using Qwen2.5-3B-Instruct, we apply reproducible perturbation profiles to
attention, MLP, normalization, embedding, and output pathways, then evaluate raw
and task-adapted checkpoints with EleutherAI `lm-evaluation-harness`. Pilot
results show strong task-specific gains after official train-split LoRA tuning,
with smaller profile-dependent differences between trait-seeded adapters and
base-LoRA controls. The current evidence supports trait profiles as a
robustness/optimization probe, but not as clinical simulations or as standalone
benchmark improvements without repeated-seed replication.

## Introduction

- Motivation: local LLMs are editable enough to study how structured weight
  changes affect strengths and weaknesses.
- Gap: most model-editing experiments optimize one global performance score
  instead of asking whether different perturbation families create different
  skill profiles.
- Contribution:
  - a reproducible perturbation framework,
  - a local Qwen benchmark matrix,
  - official benchmark evaluation with raw and LoRA-adapted checkpoints,
  - a replication plan for separating profile effects from task-tuning effects.

## Methods

### Base Model

`Qwen/Qwen2.5-3B-Instruct`

### Perturbation Profiles

Describe each profile as a non-clinical engineering profile:

- attention-path noise or scaling,
- MLP associative-path scaling,
- normalization/output pathway changes,
- layer-banded edits,
- deterministic seeds.

### Training

- LoRA adapters trained on official training splits.
- Same rank, learning rate, gradient accumulation, and max-step settings within
  each task comparison.
- Base-LoRA controls trained from the unmodified Qwen model.

### Evaluation

- `lm-evaluation-harness`
- CUDA device `cuda:0`
- `dtype=float16`
- `--apply_chat_template`
- Primary tasks: ARC-Challenge, PIQA, OpenBookQA, WinoGrande.

## Results To Include

### Table 1: Raw Perturbation Results

Report raw profile scores against unmodified Qwen baseline across official
tasks. Include confidence intervals and repeated seed means once the replication
matrix is complete.

### Table 2: Task-Specific LoRA Gains

Report each tuned checkpoint against untouched baseline and base-LoRA controls.
This table should make clear that the largest gains come from supervised
task-specific tuning.

### Figure 1: Skill Winners By Task

Use `qwen_trait_skill_winners.svg` as the pilot figure.

### Figure 2: Base-LoRA Controls

Use `qwen_base_lora_controls.svg` to show the difference between large
task-tuning gains and smaller trait-seed edges.

### Figure 3: ARC Optimization Attempts

Use `qwen_arc_optimization_attempts.svg` to show that simply increasing LoRA
capacity or changing one seed did not improve the current ARC winner.

### Figure 4: Replication Distributions

Needed before journal submission: seed-distribution plots for the top
profile/task pairs versus repeated base-LoRA controls.

## Current Pilot Result Language

Safe wording:

```text
In pilot runs, trait-seeded LoRA adapters showed task-dependent ordering: the
ADHD-like seed was strongest on ARC-Challenge raw accuracy, mania-like on
ARC-Challenge normalized accuracy, OCD-like on PIQA raw accuracy and OpenBookQA
normalized accuracy, and autism-like on PIQA normalized accuracy.
```

Do not write:

```text
ADHD improves pattern recognition by 33%.
```

Better:

```text
An ADHD-like perturbation seed followed by ARC-Challenge LoRA tuning improved
ARC-Challenge raw accuracy by 33.3% relative to the untouched Qwen baseline;
however, a base-Qwen LoRA control explained most of that gain, leaving a
smaller trait-seed edge that requires repeated-seed replication.
```

## Limitations

- Profile names are metaphors, not diagnoses.
- Current pilot has uneven seed coverage.
- Some comparisons use one training seed.
- Official train-split LoRA changes the research question from raw perturbation
  to trait-seeded supervised adaptation.
- Multiple comparisons require correction or pre-registered target metrics.

## Submission-Ready Checklist

- At least 5 perturbation seeds for each primary profile/severity.
- At least 5 base-LoRA training seeds per task.
- Mean and confidence interval tables, not only best seed tables.
- Fixed primary metrics before final runs.
- All raw JSON outputs archived or released separately because they are too
  large/noisy for the main git repo.
- README language keeps the clinical-simulation boundary clear.
