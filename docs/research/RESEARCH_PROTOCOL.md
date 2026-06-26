# MentallyChallenged Qwen Research Protocol

## Research Question

Can reproducible, trait-inspired weight perturbations create measurable skill
specialization in a local instruction-tuned language model after controlled
evaluation on official benchmark tasks?

The study does **not** test whether language models have mental disorders. The
profile names are engineering labels for structured perturbation recipes.

## Current Evidence Level

The repository now contains a pilot dataset parsed from local
`lm-evaluation-harness` outputs:

- `official_results_all.csv`: all parsed official metric rows.
- `qwen_trait_claims.csv`: Qwen rows compared with the matching Qwen baseline.

This is enough for a pilot report, poster, or pre-registration-style methods
writeup. It is **not yet enough** for a strong journal claim because the largest
headline gains are mostly explained by task-specific LoRA training, while the
trait-seed edges over base-LoRA controls are small and need repeated-seed
replication.

## Primary Hypotheses

1. Raw perturbation hypothesis:
   Different perturbation profiles produce different benchmark tradeoff
   patterns before supervised tuning.

2. Trait-seeded optimization hypothesis:
   Given the same official training split and LoRA recipe, some perturbation
   seeds produce consistently better task-specialized adapters than adapters
   trained from the unmodified base model.

3. Skill specialization hypothesis:
   The best profile depends on the skill being measured rather than one profile
   dominating all tasks.

## Primary Model

`Qwen/Qwen2.5-3B-Instruct`

This model is large enough to show meaningful benchmark behavior and small
enough to run on the target local machine with 32 GB RAM and 16 GB VRAM.

## Profiles For The Main Study

Use the strongest pilot profiles first:

- `adhd_like`: attention jitter plus associative MLP boost.
- `mania_like`: associative fluency and output-energy boost.
- `ocd_like`: over-stabilized checking/exactness profile.
- `autism_like`: sharpened attention/detail stability profile.

Optional secondary profiles after the main grid:

- `dyslexia_like`
- `anxiety_like`
- `depression_like`
- `dementia_like`

## Official Benchmark Tasks

Primary tasks:

- `arc_challenge`: science and pattern reasoning.
- `piqa`: physical commonsense.
- `openbookqa`: open-book science QA.
- `winogrande`: commonsense coreference.

Secondary tasks when runtime allows:

- `hellaswag`: grounded commonsense completion.
- `mmlu`: broad knowledge and reasoning.
- `gsm8k`: math reasoning.

## Minimum Journal-Grade Replication Matrix

For the primary study:

- Profiles: 4 primary profiles.
- Severities: `0.25`, `0.5`, `0.75`.
- Perturbation seeds: at least 5 per profile/severity.
- Tasks: `arc_challenge`, `piqa`, `openbookqa`, `winogrande`.
- Controls:
  - unmodified Qwen baseline on every task.
  - base-Qwen LoRA control for each task with the same LoRA settings.
  - repeated base-Qwen LoRA controls with at least 5 training seeds for each
    task-specific adapter.

The smallest publishable core is therefore:

```text
4 profiles * 3 severities * 5 seeds * 4 raw tasks = 240 raw evaluations
4 profiles * 3 severities * 5 seeds * 3 LoRA tasks = 180 tuned evaluations
3 LoRA tasks * 5 base-control seeds = 15 base-control tuned evaluations
```

That is a large local run. A reasonable staged version is:

1. Raw-only replication across all profiles/severities/seeds/tasks.
2. LoRA replication only for the top two profile/severity pairs per task.
3. Base-LoRA repeated controls for the same task set.

## Analysis Plan

For each task and metric:

1. Report score, standard error, and 95% confidence interval from the official
   harness output.
2. Compare raw perturbation checkpoints against the unmodified baseline.
3. Compare trait-seeded LoRA checkpoints against repeated base-LoRA controls.
4. Report mean, standard deviation, and bootstrap confidence intervals across
   perturbation seeds.
5. Treat a profile as promising only if its mean edge over the matched
   base-LoRA control is positive and larger than the seed-to-seed variance.

Avoid claiming clinical realism. Use language like:

```text
trait-inspired structured perturbation
```

or:

```text
profile-seeded task adaptation
```

## Current Pilot Takeaways

The pilot data supports these careful claims:

- Task-specific LoRA training produces large official benchmark gains.
- The best profile differs by task/metric in the current runs.
- ADHD-like seed200 is the current best raw ARC-Challenge accuracy seed after
  ARC LoRA, but seed201 did not replicate the same score.
- Mania-like is strongest for ARC normalized accuracy in the current matrix.
- OCD-like and autism-like are promising for PIQA/OpenBookQA variants.

The pilot data does **not** yet support these stronger claims:

- That a trait perturbation alone significantly improves Qwen across official
  benchmarks.
- That any profile is robustly better than base-LoRA controls.
- That the profiles accurately simulate human disorders.

## Reproduction Commands

Raw-only replication pilot:

```powershell
$env:CWL_RESEARCH_PROFILES = "adhd_like,mania_like,ocd_like,autism_like"
$env:CWL_RESEARCH_SEVERITIES = "0.25,0.5,0.75"
$env:CWL_RESEARCH_SEEDS = "100,101,102,103,104"
$env:CWL_RESEARCH_TASKS = "arc_challenge,piqa,openbookqa,winogrande"
.\scripts\run_research_replication_matrix.ps1 -RawOnly
```

Full replication with task-specific LoRA on supported tasks:

```powershell
$env:CWL_RESEARCH_PROFILES = "adhd_like,mania_like,ocd_like,autism_like"
$env:CWL_RESEARCH_SEVERITIES = "0.25,0.5,0.75"
$env:CWL_RESEARCH_SEEDS = "100,101,102,103,104"
$env:CWL_RESEARCH_TASKS = "arc_challenge,piqa,openbookqa"
$env:CWL_RESEARCH_MAX_STEPS = "4000"
.\scripts\run_research_replication_matrix.ps1
```

Regenerate research tables from local raw outputs:

```powershell
.\.benchvenv\Scripts\python scripts\collect_research_results.py
```
