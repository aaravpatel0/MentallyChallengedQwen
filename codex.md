# Next Codex session: GPU research handoff

Read this before changing the project. The goal is a defensible, potentially
novel JMIDS paper on efficient Qwen-based physical decision-making, followed
by a separate drone deployment paper. **No revolutionary result has been
demonstrated yet.** Do not claim one from plans, synthetic-only scores, or
four-example smoke tests.

## Current evidence

- `docs/research/RESEARCH_PIVOT.md` defines the candidate method,
  Intervention-Aligned Sparse Adaptation (IASA): select a small LoRA budget
  using causal/nuisance interventions, then test paired action behavior.
- `docs/research/PHYSICAL_STUDY_RUNBOOK.md` documents the implemented
  simulator, paired-data training, module-selection, and evaluation scripts.
  The grid task is too simple for a paper claim; a hand-coded planner solved
  all tested episodes. GPU Qwen training has not been run here.
- `docs/research/NURISK_EVENT_GATE_PILOT.md` records a negative simulated
  bird's-eye-view proximity-gate pilot. The learned gate saved zero queries
  at its conservative threshold.
- `docs/research/PULP_DRONET_EVENT_BENCHMARK.md` records a negative real
  nano-drone-image gate pilot. On location-held-out sequences, the learned
  gate saved 15% of oracle refreshes but missed 12/60 collision-label
  onsets; pixel difference was better. Qwen3.5-0.8B returned parseable
  answers on four curated calibration images, but that is not accuracy.
- `results/`, `models/`, and `data/` are gitignored. The commit does **not**
  transfer downloaded datasets, model weights, adapters, or experiment
  results. Regenerate or download them on the GPU computer as needed.

## First steps on the NVIDIA GPU computer

1. Check the exact GPU model/VRAM with `nvidia-smi`, install a CUDA-enabled
   PyTorch build compatible with that machine, and verify
   `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.
   This checkout currently used CPU-only PyTorch on an Intel Arc machine.
2. Install this package and physical extras in a fresh environment:
   `python -m pip install -e ".[physical]"`. Run
   `python -m unittest discover -s tests -q` before training.
3. Confirm model revisions, data hashes, random seeds, package versions,
   trainable parameter counts, peak VRAM, latency, and every rejected/invalid
   action in saved run manifests. Do not use the held-out test set for model,
   prompt, rank, threshold, or layer selection.
4. Run a tiny ordinary-LoRA and IASA smoke test on training/dev data using
   `scripts/generate_physical_pairs.py`, `scripts/train_physical_lora.py`, and
   `scripts/evaluate_physical_model.py`. Inspect each script's `--help` and
   the runbook for exact arguments. Match model, data, LoRA rank/parameter
   budget, steps, and seeds across controls. Fix runtime issues before large
   sweeps. If 4B does not fit, document a smaller model choice rather than
   silently changing the comparison.

## Research priority after the smoke test

The decisive missing piece is **image-grounded, action-aligned causal data**.
Extend the simulator or use a suitable released sequential benchmark so each
observation has a known goal, verified optimal high-level action, and
interventions that either change that action or leave it invariant. Hold out
entire scenes/locations and intervention families. Include dynamics and
closed-loop rollouts; the current grid and NuRisk proxy are insufficient.

Then compare, at matched budgets and at least five paired seeds:

- frozen Qwen, ordinary LoRA on the same paired data, random layer selection,
  and IASA;
- IASA without each causal/nuisance term and without selected modules;
- strong published adaptation/compression and tiny-controller baselines
  relevant to the actual task.

Primary evidence must include held-out closed-loop success, action-change
sensitivity, nuisance stability, invalid actions, retained general ability,
latency, peak VRAM, and uncertainty across scenes and seeds. A method claim
requires a repeatable improvement over ordinary paired-data LoRA, not merely
over the untouched base model. If it fails, report the negative result and
change the hypothesis.

## Drone boundary

Do **not** use Qwen output as a direct flight controller. A separately
validated fast controller and sensor-based hazard guard must retain authority;
Qwen, if useful, should propose sparse high-level intent. The current gate
misses too many hazard onsets for that role. PULP-Dronet v3 data are
[CC BY-NC-SA 4.0](https://zenodo.org/records/13348430); resolve licensing
before company-facing commercial use. Do not claim onboard latency, energy,
or safety until measured on a named edge board and then tested on a static
rig before supervised flight.
