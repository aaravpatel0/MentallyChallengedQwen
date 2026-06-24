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
