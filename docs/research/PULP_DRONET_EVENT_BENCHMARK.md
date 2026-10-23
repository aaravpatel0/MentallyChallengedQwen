# Real-flight event-gate benchmark (exploratory)

Source: [PULP-Dronet v3 original drone dataset](https://zenodo.org/records/13348430),
archive `Dataset_PULP_Dronet_v3.zip`, MD5
`3aefdd526ab291aaa2ac01c0b4c0be47`. Its license is
**CC BY-NC-SA 4.0**; do not bundle it into this repository or use it in a
commercial product without resolving rights. The associated
[Tiny-PULP-Dronet v3 paper](https://arxiv.org/abs/2407.12675) is a strong
existing edge-compute baseline: small drone navigation models already exist.
Claiming that Qwen is uniquely suited to low-level steering would be weak.

The local index reads original `labeled_images.csv` in capture order from
each acquisition, not `labels_partitioned.csv` (whose observed values differ
from the original for some records). The original
archive contains 309 acquisitions, 77,321 labeled frames, 5,562 changes of
discretized pilot-command/collision-label state, and 252 collision-label
onsets. A command is `left` if the original yaw label exceeds +5, `right`
below -5, and `straight` otherwise. **The yaw unit is unresolved:** the
dataset description says normalized [-1,+1], while the archive contains
values near ±90 (and a public issue notes the discrepancy). The ±5 raw-unit
deadband is therefore an exploratory proxy, not a calibrated control limit.
The published collision label indicates an obstacle in view within
2 m, **not an impact or an independently verified avoidance action**.

## Leakage-resistant split

The benchmark holds out full acquisition locations, not random frames:

| Split | Locations |
| --- | --- |
| Calibration | `almalabor`, `almalabor_outdoor`, `gallery` |
| Final held-out | `risorgimento`, `risorgimento_outdoor`, `micrel` |
| Fit | All other locations, including all `unknown` records as one group |

These sets were fixed after auditing the archive metadata and before
evaluating image scores. They prevent same-location imagery appearing across
fit/calibration/test, but they are not independent institutions or hardware.
Pilot commands can reflect an unobserved destination, route, or operator
intent; images alone need not identify the correct steering command. Label
transitions can also reflect control jitter. Therefore this is a **gate
stress-test**, not supervised optimal navigation.

## Run

```powershell
.\.venv\Scripts\python scripts\index_pulp_dronet.py `
  --archive results\external\pulp-dronet-v3\Dataset_PULP_Dronet_v3.zip `
  --output results\external\pulp-dronet-v3\index.json

.\.venv\Scripts\python scripts\evaluate_pulp_event_gate.py `
  --archive results\external\pulp-dronet-v3\Dataset_PULP_Dronet_v3.zip `
  --output results\external\pulp-event-gate-v1 --alpha 0.05

.\.venv\Scripts\python scripts\recalibrate_pulp_hazard.py `
  --source results\external\pulp-event-gate-v1 `
  --output results\external\pulp-event-gate-v1\joint-calibration.json `
  --alpha 0.05
```

The second script compares a small learned image-change gate, mean pixel
difference, periodic refresh at development-matched query rate, periodic
refresh at development-matched missed-event count, and always querying. It
also counts missed collision-label onsets separately. Both threshold and
period are selected only on calibration locations. The order-statistic miss
bound assumes exchangeable positive events; temporally correlated frames
and location shift violate the simple interpretation. Refresh uses an oracle
label, so this is an optimistic bound on a future sparse-VLM system.

## First held-out result: not acceptable for a safety-sensitive gate

The split contains 202 fit, 60 calibration, and 47 held-out acquisitions.
The held-out locations contain 16,172 frames, 1,134 changes in the
discretized command/label state, and 60 collision-label onsets.

| Policy | Queries | Missed state changes | Missed collision-label onsets |
| --- | ---: | ---: | ---: |
| Learned global image gate | 13,735/16,172 | 83/1,134 | 12/60 |
| Pixel difference | 14,478/16,172 | 54/1,134 | 8/60 |
| Periodic chosen on calibration | 16,172/16,172 | 0 | 0 |
| Always query | 16,172/16,172 | 0 | 0 |

The learned gate was worse than the trivial pixel threshold on event misses.
Calibrating a joint threshold against both command changes and collision-label
onsets gave 13,759 queries, 82 missed state changes, and still 12 missed
onsets. The pixel baseline under the joint threshold gave 14,589 queries,
48 missed state changes, and 7 missed onsets. The nominal 5% marginal bound
did not transfer across locations: held-out onset misses were 20% for the
learned gate. This is not evidence of a defect in conformal calibration;
its exchangeability premise is not met. The `almalabor_outdoor` calibration
group has only 11 onset events, too few for a nontrivial rank at 5%; a
strict per-location threshold would query every frame.

This rules out the current **global appearance-change gate** for
safety-sensitive sparse VLM invocation. The pilot needs either a stronger
target/hazard signal or an independent sensor/controller that handles hazards
without waiting for Qwen. A front ToF range reading is present in the source
logs, but using it to trigger on this benchmark risks circularity because
the collision label was partly derived from that sensor. Any multimodal
follow-up must disclose that dependency and test on independently labeled
hazards.

Do not call a query reduction a model improvement until Qwen is actually
run at refresh points and its action quality, end-to-end latency, energy,
and closed-loop behavior are measured against the published tiny CNN and
periodic/pixel baselines. A two-rate architecture—fast separately validated
controller plus sparse semantic VLM—could be worthwhile for **high-level
intent**, not for replacing the flight controller. That remains a hypothesis.

## Qwen3.5-0.8B feasibility smoke test

`scripts/smoke_pulp_qwen35.py` ran four **calibration-only** frames with
non-thinking, deterministic 16-token generation on the current CPU. All four
responses parsed as YES/NO; three agreed with the dataset's collision label.
Median generation time was 2.70 s per frame, excluding image loading and
model startup. Four curated frames are not an accuracy estimate, and the
dataset collision label is not independent of its ToF sensor. The local
PyTorch build is CPU-only and this PC exposes Intel Arc, not the user's
NVIDIA GPU on another PC. These timings do not predict GPU or drone latency.
