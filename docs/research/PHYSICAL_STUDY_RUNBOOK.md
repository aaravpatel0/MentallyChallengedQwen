# Runbook for the implemented physical-pair pilot

**Status:** CPU-verified v2 data and baselines. The earlier two-step LoRA smoke test used the obsolete v1 data; it proves software wiring only and must not be treated as a v2 result. No full Qwen3-4B training or GPU benchmark has been run in this checkout. This is a text-state grid navigation diagnostic, not a multimodal physical-AI result or a research-ready journal experiment.

## What is implemented

- A deterministic grid simulator with a shortest-path oracle and closed-loop rollouts.
- Paired scenes: blocking the first route step forces a different **unique** shortest-route action; changing marker color leaves it unchanged.
- Disjoint train/development/test JSONL files, with larger and more obstructed test grids.
- Qwen3-compatible text prompts with an explicit one-token action check.
- Ordinary paired-data LoRA and an experimental intervention-aligned loss.
- Exact module selection by attention/MLP group and early/middle/late layer band.
- Development-set probe selection under parameter and performance constraints.
- Per-scene evaluation, rollout outcomes, and a paired scenario bootstrap for one run per condition.

The model code uses `AutoModelForCausalLM`, so start with `Qwen/Qwen3-4B`. Qwen3.5 is multimodal and needs a separate processor and architecture validation. The current code does not support it.

## Setup

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\python -m pip install -e ".[physical]"
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Generate a versioned pilot dataset:

```powershell
.\.venv\Scripts\python scripts\generate_physical_pairs.py `
  --output data\physical_pairs_v2 --train 1000 --dev 200 --test 400 --seed 1234
```

The final test is deliberately a distribution shift: 9x9 grids with 20% obstacles versus 7x7 grids with 14% obstacles for train and development. This is a toy shift, not evidence of transfer to real flight scenes.

The v1 generator used a single tie-broken action as its label. In an audit of 30 old smoke-test pairs, 22 had multiple equally optimal actions in the base or causal scene. Those pairs did **not** establish a forced causal action change. The v2 generator rejects all such pairs; 0 of 1,000 generated training pairs are ambiguous. Do not reuse v1 results.

## Non-LLM baselines and task validity

```powershell
.\.venv\Scripts\python scripts\evaluate_physical_baselines.py `
  --data data\physical_pairs_v2\test.jsonl --policy oracle `
  --rollouts 400 --output results\physical\v2-oracle-test

.\.venv\Scripts\python scripts\evaluate_physical_baselines.py `
  --data data\physical_pairs_v2\test.jsonl --policy greedy `
  --rollouts 400 --output results\physical\v2-greedy-test
```

On the generated 400-pair test, shortest-path search reached 100% causal rollout success in 0.654 seconds total on this CPU. A simple one-step Manhattan greedy policy reached 16.25% in 0.029 seconds. These are local script timings, not standardized latency measurements. **Because the full map is supplied, search solves this task exactly and cheaply.** A Qwen result on this fixture cannot by itself support a claim of superior planning or revolutionary physical AI. The paper task must add uncertain perception, partial observation, dynamics, or other conditions under which the planner does not already receive the correct full state; it must still compare against perception-plus-planner systems.

## Partial-visual diagnostic and its negative result

`visual_navigation.py` renders a local occupancy observation with an appearance-changing palette, hides unseen cells, and requires exploration across steps. The policy receives only the rendered image and mission goal coordinates. A calibrated image parser plus a frontier planner is the non-LLM comparator:

```powershell
.\.venv\Scripts\python scripts\evaluate_visual_navigation.py `
  --data data\physical_pairs_v2\test.jsonl --radius 2 `
  --output results\physical\visual-v2-test
```

On 400 test pairs, this baseline reached 100% success for base, causal, and nuisance episodes, with zero collisions; 91.25% of causal interventions changed its first action, and the palette switch never changed its first action. This is a **negative result for the proposed synthetic benchmark**: hiding map cells and recoloring a diagram are insufficient to create a meaningful need for a VLM. Do not use these results to claim model novelty. The next benchmark must use independent, imperfect perception and compare against a perception-plus-planner pipeline, not just a geometry-only oracle.

The one-image `smoke_visual_qwen35.py` command checks Qwen3.5 multimodal loading and inference. Qwen3.5-0.8B at pinned commit `2fc06364715b967f1860aea9cf38778875588b17` loaded on this CPU. Its first free-form answer did not obey the one-digit instruction; forced four-action next-token scoring selected the same move as the planner on that **single** image. Neither observation establishes navigation skill. The downloaded model weights alone occupy 1.75 GB; LoRA on a larger backbone would not reduce inference cost. A relevant external anchor is [CausalPhys](https://haorentang.github.io/CausalPhys/) for visual physical reasoning; it is predominantly QA rather than closed-loop action. [CausalDriveBench](https://huggingface.co/datasets/causaldrivebench/CausalDriveBench) has action-level counterfactuals but requires separately licensed nuScenes imagery. Neither can substitute for an action benchmark by itself.

An exploratory no-thought, forced-next-token probe on 10 **development** pairs made the limitation concrete: Qwen3.5-0.8B chose action `0` on all 30 static images, agreed with the partial-map planner on 30% of base and 20% of causal cases, and had 0% causal first-action change. The run took 91.806 seconds of CPU inference for 30 images on this machine. The result is **not** a fair estimate of visual reasoning: on the same first three pairs, simply prefilling the assistant with `Action: ` changed every predicted base action from `0` to `1` without changing any image. Scoring direction words after `Direction:` again produced the same choice on all nine images. The forced-choice protocol is dominated by response-context effects.

Free-form thinking-mode generation was also inconclusive: after 256 generated tokens on one image, the 0.8B model had not emitted the requested `FINAL:` action and had begun inventing grid cells from the legend. This is a single synthetic image and a specific prompt, not evidence of general model incapability. Treat the evaluation interface as unresolved and do not report these numbers as action accuracy or onboard latency.

## Independent image data staging

`index_causalphys_images.py` stages a version-pinned, image-only index without downloading the full corpus:

```powershell
.\.venv\Scripts\python scripts\index_causalphys_images.py `
  --limit 12 --output results\external\causalphys-behaviour-selection-12.jsonl
```

The 12 indexed records come from CausalPhys commit `195263fc14014a8e083bfb4478ad1824faca3c1d`; their annotations and referenced image paths were verified. This is a **convenience sample, not an official test split**. A manual check found mixed tasks—some ask what direction a person *should* move, others ask what direction they *did* move—and at least one conditional question whose single still image does not clearly show the agent. Audit answerability and group by source scene before scoring any model. This dataset can serve as an external visual-reasoning anchor, but not as closed-loop drone evidence.

## Establish the paired-data baseline

Run on a CUDA machine with sufficient measured memory. If training fails from memory pressure, reduce model size or investigate quantized LoRA and report the change. Do not silently change batch size or rank for one method only.

```powershell
.\.venv\Scripts\python scripts\train_physical_lora.py `
  --model Qwen/Qwen3-4B --train data\physical_pairs_v2\train.jsonl `
  --mode ordinary --groups attention_qk,attention_vo --band all `
  --rank 4 --steps 300 --seed 100 --output models\physical\ordinary-seed100

.\.venv\Scripts\python scripts\evaluate_physical_model.py `
  --model Qwen/Qwen3-4B --adapter models\physical\ordinary-seed100 `
  --data data\physical_pairs_v2\dev.jsonl `
  --rollouts 200 --output results\physical\ordinary-dev-seed100
```

`research_run.json` records the model, target modules, trainable parameter count, seed, training file hash, and runtime. `summary.json` and `predictions.jsonl` record evaluation results. Check these files before comparing runs.

## Probe and select layer groups on development data

Train multiple IASA probes using the **same** seed, training file, steps, rank, and mode. Change only `--groups` and `--band`. Example candidate:

```powershell
.\.venv\Scripts\python scripts\train_physical_lora.py `
  --model Qwen/Qwen3-4B --train data\physical_pairs_v2\train.jsonl `
  --mode iasa --groups attention_qk --band middle `
  --rank 4 --steps 300 --seed 100 --output models\physical\probe-qk-middle

.\.venv\Scripts\python scripts\evaluate_physical_model.py `
  --model Qwen/Qwen3-4B --adapter models\physical\probe-qk-middle `
  --data data\physical_pairs_v2\dev.jsonl `
  --rollouts 200 --output results\physical\probe-qk-middle
```

Repeat for predeclared candidates such as `attention_qk`/`attention_vo`/`mlp` crossed with `early`/`middle`/`late`, and optionally combined groups. Select only from completed development runs:

```powershell
.\.venv\Scripts\python scripts\select_physical_modules.py `
  --probe results\physical\probe-qk-middle `
  --probe results\physical\probe-vo-middle `
  --probe results\physical\probe-mlp-middle `
  --max-params 1000000 --min-base 0.5 --min-nuisance 0.5 `
  --primary causal_rollout_success `
  --output results\physical\selected-modules.json
```

The numeric limits above are **example settings**, not validated thresholds. Fix them before looking at development scores. The selector checks that probes used the same data, seed, model, and training recipe. It chooses one tested candidate; it does not infer that separately trained groups will combine additively.

## Confirmatory runs and comparison

Freeze the chosen groups, band, rank, steps, prompt, data revision, primary metric, and test set. Train the selected IASA condition and an ordinary LoRA control with the **same groups and rank** using at least five matched training seeds. Evaluate each on the locked test split, including all rollouts. Use other candidate methods from [RESEARCH_PIVOT.md](RESEARCH_PIVOT.md) as additional controls before making a method claim.

For one matched seed, compare per-scenario outcomes:

```powershell
.\.venv\Scripts\python scripts\compare_physical_runs.py `
  --baseline results\physical\ordinary-test-seed100 `
  --candidate results\physical\iasa-test-seed100 `
  --metric causal_rollout_success `
  --output results\physical\comparison-seed100.json
```

That script bootstraps **scenarios within one run**. It does not account for training-seed variation. The journal analysis must aggregate matched differences across all runs and report seed-to-seed uncertainty.

## Current limitations and next engineering work

1. The simulator covers grid navigation only. Add manipulation, dynamic changes, and independent real-scene observations before claiming broad physical reasoning.
2. The nuisance intervention is textual marker color. An image-grounded study needs controlled visual nuisance changes and verified scene geometry.
3. The training loop loads a full-precision 4B model and batches three prompts per pair. Measure memory and add an explicitly documented QLoRA option if required.
4. The current retention measure is performance on base scenes. Add external anchor tasks to measure general language and reasoning skill loss.
5. Qwen3 compatibility is checked by tensor names and tokenization at runtime. Actual GPU training and harness integration remain unverified here.
6. Module selection currently compares completed probes; a stronger method would jointly optimize the layer/rank budget and validate its cost on target hardware.
7. Keep raw per-scene records, model revisions, package versions, device details, and final analysis scripts with the paper release.

The pilot is useful when it establishes that ordinary paired-data LoRA and IASA can be run and scored fairly. The paper becomes meaningful only if the method wins consistently against matched controls on more realistic held-out physical tasks.
