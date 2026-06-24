# Benchmark Notes

Base model:

```text
Qwen/Qwen2.5-3B-Instruct
```

Matrix run:

```powershell
.\scripts\run_disorder_matrix.ps1
```

Severity:

```text
3.0
```

## Summary

| Variant | Smoke | Challenge | Notes |
| --- | ---: | ---: | --- |
| Baseline | 4/5 | 3/5 | Strong baseline; strict JSON task fails because output is fenced. |
| ADHD-like | 4/5 | 2/5 | Keeps easy tasks; loses harder reasoning, including syllogism. |
| Dementia-like | 0/5 | 0/5 | Too destructive at severity 3.0; produces repetition and instruction drift. |
| Depression-like | 5/5 | 2/5 | Cleaner on smoke formatting, but loses harder reasoning. |

## Initial Read

The first useful severity for ADHD-like and depression-like profiles is around `3.0`: the model stays coherent, but challenge-suite reasoning degrades.

The dementia-like profile at `3.0` is overpowered. It should be swept at lower severities such as `0.75`, `1.0`, `1.5`, and `2.0` to find a degradation band that hurts recall/context use without collapsing instruction following.

## Generated Artifacts

The generated model checkpoints and raw benchmark outputs are intentionally git-ignored:

- `models/qwen2.5-3b-adhd-like-s3`
- `models/qwen2.5-3b-dementia-like-s3`
- `models/qwen2.5-3b-depression-like-s3`
- `results/disorder-smoke.jsonl`
- `results/disorder-challenge.jsonl`
- `results/disorder-summary.csv`

## Expanded Matrix

The expanded matrix automatically discovers every `profiles/*_like.yaml` file and benchmarks each edited checkpoint on:

- `smoke`
- `challenge`
- `cognitive`

The default expanded severity is `2.0`, chosen to reduce total collapse while still creating measurable differences.

### Severity 2.0 Results

Run:

```powershell
.\scripts\run_disorder_matrix.ps1
```

Overall ranking across `smoke`, `challenge`, and `cognitive` suites:

| Rank | Variant | Score |
| ---: | --- | ---: |
| 1 | Dyslexia-like | 14/20 |
| 2 | Baseline | 13/20 |
| 2 | ADHD-like | 13/20 |
| 2 | Anxiety-like | 13/20 |
| 2 | Autism-like | 13/20 |
| 6 | Depression-like | 12/20 |
| 6 | PTSD-like | 12/20 |
| 6 | Schizophrenia-like | 12/20 |
| 9 | OCD-like | 11/20 |
| 9 | Panic-like | 11/20 |
| 11 | Insomnia-like | 10/20 |
| 11 | Mania-like | 10/20 |
| 13 | Substance-impairment-like | 9/20 |
| 14 | Dementia-like | 6/20 |

Interpretation: dyslexia-like wins this tiny benchmark by one task because it fixes the baseline spelling reversal failure while preserving most other baseline strengths. Treat that as an interesting perturbation artifact, not a claim that the profile is generally better. The next serious step is to add larger, less brittle benchmark sets so the ranking is not decided by one exact-match item.

Suite winners:

- `smoke`: most variants tie at `4/5`; dementia-like and substance-impairment-like lag.
- `challenge`: many variants tie baseline at `3/5`; ADHD-like, OCD-like, dementia-like, and mania-like lag.
- `cognitive`: ADHD-like and dyslexia-like lead at `7/10`; baseline, anxiety-like, and autism-like score `6/10`.
