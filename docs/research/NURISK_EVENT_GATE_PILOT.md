# NuRisk event-gate pilot: negative result

This is an exploratory **proximity-change proxy**, not NuRisk's published risk
task, a navigation action, or a drone safety result. The source is the
[NuRisk dataset](https://huggingface.co/datasets/Yuan-avs/Nurisk), pinned at
`a1f2eed8daacfa822644550475df631e91127a7f`. We define `near` when the
reported Euclidean relative distance for the question's named agent is below
8 m, and `far` otherwise. A transition is a `near`/`far` change between
adjacent frames. The 8 m threshold is arbitrary and does not describe a safe
stopping distance.

## Reproduction

```powershell
.\.venv\Scripts\python scripts\prepare_nurisk_event_probe.py `
  --output results\external\nurisk-proximity-v1 `
  --download-images --workers 8

.\.venv\Scripts\python scripts\train_event_gate.py `
  --source results\external\nurisk-proximity-v1 `
  --output results\external\nurisk-gate-v1 --alpha 0.1
```

The first command scans the first 500 training and 300 validation rows via
the dataset viewer, excludes records without five ordered distances, selects
one episode per scenario, balances changing and nonchanging episodes, and
downloads only selected composites. It selected 90 training episodes (30
changing) and 45 validation episodes (15 changing); 90/500 and 51/300 records
respectively were incomplete for this five-frame task. The second command
stratifies training episodes into 60 fit and 30 calibration episodes. The
45 validation episodes are untouched by fitting and threshold selection.

The gate uses eight 64×64 image-difference features and a small class-balanced
logistic model. A threshold is calibrated on the 10 changing calibration
events at nominal `alpha=0.1`. With 10 events, the rank-one order-statistic
bound is 1/11 ≈ 0.091 **only for one exchangeable future positive event**.
Neither time dependence nor dataset shift nor VLM errors are covered. Every
refresh in the replay gets the correct state from an oracle, so measured cache
errors are optimistically low.

## Held-out result (45 episodes, 225 frames, 15 transitions)

| Policy | Queries | Missed transitions | Wrong cached frames |
| --- | ---: | ---: | ---: |
| Learned gate | 225/225 | 0/15 | 0/225 |
| Pixel-difference threshold | 213/225 | 2/15 | 5/225 |
| Periodic, query-rate matched on calibration | 225/225 | 0/15 | 0/225 |
| Periodic, miss-count matched on calibration | 225/225 | 0/15 | 0/225 |
| Always query | 225/225 | 0/15 | 0/225 |

The learned gate saved **no calls**. Exploratory held-out frame-level AUC is
0.590 for the learned score versus 0.545 for pixel difference (15 positive,
165 negative transitions); these are descriptive, small-sample numbers, not a
second basis for choosing a threshold. The full source manifest, model,
calibration records, held-out records, and replay report are under ignored
`results/external/`; they are not a paper result.

## Why this does not establish the method

Each NuRisk question names a specific obstacle, while this gate receives only
whole-frame image differences. Other visible agents move too. The input
omits the target identity required to predict which proximity transition
matters. A global novelty gate can still refresh conservatively, but it cannot
reliably distinguish target events from distractors by design. The validation
data also consists of annotated simulated bird's-eye-view images, not raw
onboard camera sequences. The near/far proxy is not a verified optimal action.

## Next valid experiment

Use a sequence dataset or simulator that supplies **target identity, visual
target localization, and oracle high-level actions** at each timestep. Give
the gate the same target specification available to the VLM, and obtain the
target track from pixels or a separately measured detector—not from answer
metadata at inference. Pre-register the action-changing event definition,
scene-disjoint split, miss budget, latency accounting, and periodic/pixel/
target-tracking baselines. Evaluate actual VLM cache refreshes, closed-loop
success, and energy on named hardware. If a target-conditioned gate cannot
beat these baselines, abandon the gating claim. Do not present this pilot as a
revolutionary model change or as a safety guarantee.
