# Future paper concept: a compact Qwen for onboard physical reasoning

**Status:** Research proposal, not a trained model or demonstrated result.
**Intended role:** occasional onboard scene interpretation, goal selection, and recovery suggestions. A conventional flight controller retains stabilization and time-critical control.

## The ambitious idea

Train a small Qwen model to inherit the *useful disagreements* among several larger, differently perturbed Qwen teachers. The teachers run offline. Only one compressed student runs onboard.

Call the candidate method **Perturbation-Guided Capability Distillation (PGCD)** until a literature review establishes whether the name and specific method are distinct from existing work. Its proposed stages are:

1. **Create teacher diversity.** Start with a capable [Qwen3.5-4B or 9B](https://huggingface.co/collections/Qwen/qwen35) model. Apply small, measured edits to specific language and vision-layer groups. Train all teachers on the same verified physical-task data. Include unmodified and random-noise teachers.
2. **Find informative cases.** In a simulator, collect cases where teachers disagree, fail, recover, or express high uncertainty. Keep cases with simulator-verifiable outcomes. Do not assume disagreement itself means useful diversity.
3. **Distill decisions, not long prose.** Train a [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) student (and a [2B](https://huggingface.co/Qwen/Qwen3.5-2B) comparison) to predict a compact action proposal, confidence/abstention signal, and concise reason code from the scene and goal. Prefer correct teacher trajectories; penalize invalid actions using simulator feedback.
4. **Compress according to sensitivity.** Quantize the student and test which layers cause the largest loss of task success when precision is reduced. Preserve higher precision only in sensitive layers. Compare against uniform 4-bit and 8-bit quantization at the same memory limit.
5. **Spend compute only when needed.** Reuse the last decision until a meaningful change in the estimated scene, goal, or uncertainty triggers a new model call. Measure decision age and missed changes. This is event-triggered high-level reasoning, never a substitute for the flight controller's real-time loop.

The research question is whether **structured teacher diversity plus verified failure-case distillation** yields better performance per watt and per megabyte than direct tuning, ordinary distillation, or compression alone. Quantization, teacher-student distillation, and adaptive inference already exist; the combination is a hypothesis, not automatically a novel result. Compare with prior work on [low-bit vision-language models](https://arxiv.org/abs/2511.08914), [adaptive VLA computation](https://arxiv.org/abs/2604.05672), and [on-robot deployment costs](https://arxiv.org/abs/2604.24447).

## What the onboard model actually does

The model takes a low-rate camera observation or compact scene state, a mission-level goal, and recent observations. It outputs one of a small set of high-level decisions, for example `continue`, `inspect_again`, `choose_clear_route`, `return_to_safe_state`, or `request_operator_review`. A deterministic validator checks that the output is in the allowed set. The flight controller and established navigation stack handle actuator commands, trajectory tracking, obstacle constraints, and failsafes.

This division keeps the research measurable: the Qwen student can be judged on useful decisions and compute cost without pretending that text generation is a high-frequency control algorithm.

## Research comparison

All candidates get the same training examples, image resolution, context budget, and evaluation scenarios. Match total training compute where feasible; report it where matching is impossible.

| Candidate | What it tests |
| --- | --- |
| 0.8B Qwen, task fine-tuned and quantized | Small-model baseline |
| 2B Qwen, task fine-tuned and quantized | Value of simply using a larger student |
| 0.8B distilled from one unmodified 4B teacher | Ordinary distillation baseline |
| 0.8B distilled from multiple unmodified-seed teachers | Value of multi-teacher training alone |
| 0.8B distilled from magnitude-matched random-perturbation teachers | Value of perturbation without proposed structure |
| PGCD 0.8B, uniform quantization | Test teacher-selection method |
| PGCD 0.8B, sensitivity-based mixed precision | Test the compression method |
| PGCD 0.8B, mixed precision plus event triggering | Test the complete system |

Add an ablation that removes simulator-verified failure cases. This isolates whether difficult data, rather than weight perturbation, explains any gain.

## Data and evaluation

Extend the simulator in [PHYSICAL_AI_PAPER_PLAN.md](PHYSICAL_AI_PAPER_PLAN.md) with camera frames, sensor-state summaries, changed obstacles, degraded observations, and interrupted plans. Every scenario needs a replayable ground-truth outcome. Keep training, development, and final-test combinations disjoint.

Primary measures:

- Task success on held-out layouts and object combinations.
- Constraint violations and failure-to-abstain rate.
- Recovery success after a changed scene or failed action.
- End-to-end time to a valid high-level decision, including vision processing.
- Peak RAM/VRAM, storage, energy per decision, and thermal behavior on the actual edge device.

Plot a **Pareto frontier** of task success versus peak memory, latency, and energy. Compare paired decisions on the same scenario seeds across methods. Report variability across teacher perturbation seeds and student training seeds. A single dramatic demo is supporting material, not evidence of general performance.

Set deployment thresholds only after choosing the target board, camera, battery, and decision frequency. Example *proposed* thresholds for an initial design review are under 2 GB model storage, under 4 GB runtime memory, and a useful high-level decision in under 500 ms at the selected image size. These are targets to test, not current capabilities or universal drone requirements.

## Novelty test

The contribution is worth a paper only if all of the following hold:

1. The structured teacher pool beats equally costly unmodified and random-perturbation teacher pools after student distillation.
2. Gains persist across unseen scenes and repeated seeds.
3. The compact student improves the measured success/latency/energy tradeoff over direct fine-tuning and ordinary distillation.
4. Safety-relevant failure rates do not rise in exchange for average task success.
5. The method is described precisely enough that another team can reproduce the teachers, data selection, student training, and compression.

If perturbations add nothing, publish the negative result or pursue verified failure-case distillation as a separate study. Do not rename a standard compression pipeline and call it novel.

## Build order

1. Choose the edge computer and measure its available RAM, accelerator support, sustained power, and thermal limits.
2. Build a plain 0.8B/2B Qwen inference baseline on that device. Record real latency, memory, and energy; do not estimate from parameter count alone.
3. Finish the simulator and create a locked held-out test set.
4. Train the unmodified 4B teacher and ordinary 0.8B distilled student.
5. Add measured teacher perturbations and collect disagreement/failure cases.
6. Train the PGCD student; repeat teacher and student seeds.
7. Quantize, profile layer sensitivity, and benchmark uniform versus mixed precision.
8. Add event-triggered inference and measure missed changes as well as saved compute.
9. Test first in simulation, then with a static sensor rig, then in a supervised flight test after the non-LLM control and failsafe system has been validated.

## Paper and demo deliverables

**Possible title:** *Perturbation-Guided Distillation of a Compact Multimodal Model for Onboard Physical Reasoning*.

The paper needs an explicit algorithm, complete baselines, a compute budget, multiple seeds, held-out environments, a hardware profile, failure cases, and an honest novelty comparison with related work. The demo should show synchronized camera input, scene-state changes, model decisions, validator outcomes, and measured onboard latency/power on the actual device.

The commercial pitch is a measured capability: **robust high-level physical reasoning within a specific onboard compute envelope**. Avoid promising general intelligence or flight control from a small model until tests support those claims.
