# Research pivot: intervention-aligned model editing for physical decisions

**Status:** Exploratory method with a working text-grid pilot. No validated performance claim or full Qwen checkpoint exists.
**Relationship to existing work:** Keep the Qwen2.5 disorder-named runs as historical exploratory results. The new study uses mechanistic edits and new data with simulator-verifiable outcomes.

## Why the current idea needs a deeper change

The current profiles choose tensor groups and noise magnitudes by intuition. The largest benchmark gains came from ordinary task-specific LoRA; the remaining profile edges were small and under-replicated. A newer Qwen and more examples would improve the engineering but would not solve the scientific weakness: there is no demonstrated reason that those particular edits should alter a physical skill.

The new method should make an edit *because it improves a measured causal behavior* under a fixed parameter and compute budget.

### Novelty audit (October 2026)

Do **not** present causal pairs, adaptive LoRA rank, or orthogonal gradient subspaces as original on their own. [CausalDriveBench](https://arxiv.org/abs/2609.32157) already evaluates action-level causal interventions in driving; [LAARA](https://arxiv.org/abs/2607.19391) allocates LoRA rank with Fisher estimates; [ReGRA](https://arxiv.org/abs/2610.19700) and [InfLoRA](https://arxiv.org/abs/2404.00228) use complementary or interference-reducing gradient subspaces. IASA is currently a **hypothesis about their task-specific combination**, not a demonstrated novel algorithm. A paper needs a precisely distinct mechanism and an empirical result that the nearest methods do not explain.

The present grid fixture is also insufficient as a headline task: when given the full map, breadth-first search solves the v2 test perfectly and cheaply. The next task must involve visual state estimation, hidden or changing geometry, and a perception-plus-planner baseline. A stronger model alone will not fix that study-design issue.

The partial-visual follow-up still does not suffice: a legend-calibrated image parser and frontier planner succeeded on every one of 1,200 base/causal/nuisance test episodes. The synthetic palette does not create substantive perceptual uncertainty. Do not tune a VLM to outperform this fixture; move to independent camera-grounded data or a simulator with genuinely uncertain observations.

Direct competition is also stronger than the first plan assumed. [PanoVLN](https://github.com/wangzhen-w/PanoVLN) already uses Qwen3.5-4B with confidence-guided action chunks and physical robot deployment; [VLN on the Fly](https://arxiv.org/abs/2609.20191) reports a quantized onboard aerial VLM integrated with depth, planning, and control; [RECAST](https://arxiv.org/abs/2609.32595) grounds VLM judgements in actionable cost maps. A Qwen-plus-planner stack, quantization, or confidence-triggered calls alone are not a new contribution. Any new edge mechanism must be compared directly with these ideas at matched compute and safety criteria.

Also, LoRA reduces **trainable parameters**, not the backbone's inference FLOPs or memory footprint. IASA on Qwen3-4B is therefore not, by itself, an onboard low-compute method. Any edge claim requires a separate measured compression or conditional-compute mechanism and direct latency, peak-memory, and energy comparisons on named hardware.

### Next method hypothesis: counterfactual event-gated reuse

The model-side question worth testing is whether a very small, local gate can decide when a *new* visual observation could change a cached high-level VLM decision. Train the gate on paired camera observations with verified action-changing and action-preserving interventions, then calibrate it conservatively on held-out **episodes**, not individual frames. Reuse the last high-level decision only when the gate's upper bound on action-change risk is below a predeclared threshold; otherwise run the VLM. A separate geometric safety controller must still check every proposed movement. This is **not** a claim of a new method or a safety guarantee yet.

The potential contribution is a compute-versus-missed-critical-event frontier, not a raw accuracy number: compare VLM calls, end-to-end latency, peak memory, energy, episode success, invalid actions, and the rate of missed action-changing events. Compare at matched event-miss budgets against fixed-period calls, pixel/feature difference triggers, entropy/confidence triggers, and [PanoVLN's](https://github.com/wangzhen-w/PanoVLN) confidence-guided execution. Evaluate on independently collected camera sequences or a released navigation simulator with action-aligned observations. If the gate cannot reduce real VLM calls without harming task success, discard it. Existing event-triggered navigation and adaptive VLM methods make novelty uncertain until that comparison is done.

The first [NuRisk event-gate pilot](NURISK_EVENT_GATE_PILOT.md) was negative:
the learned target-blind gate saved zero queries at the conservative threshold.
Its proximity proxy and optimistic oracle-cache replay do not support a model
or safety claim. The next experiment must provide target identity and true
action-aligned observations before further optimization.

## Proposed contribution

**Intervention-Aligned Sparse Adaptation (IASA)** is a working name. It allocates a small trainable weight budget to model components that help distinguish consequential physical changes from irrelevant visual changes.

For each simulated scene, create two types of paired observations:

- **Causal pair:** change one physical variable, such as a blocked route, object mass, reachable distance, or friction. The simulator confirms that the best high-level decision changes.
- **Nuisance pair:** change color, texture, lighting, background, or camera viewpoint while preserving the relevant physical state. The simulator confirms that the best decision stays the same.

These pairs give a precise target. The model should respond to a causal intervention and ignore a nuisance intervention. A single unpaired accuracy score cannot tell those behaviors apart.

### Candidate algorithm

1. Start with a fixed [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) model for image-grounded experiments, or [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) for a text-state feasibility stage.
2. Generate verified pairs and ordinary anchor examples from a versioned simulator. Reserve entire scene configurations and intervention values for the locked final test.
3. Give every candidate layer group a small, equal-rank LoRA probe on the *training* pairs. Score each group on a development set by its improvement in causal-pair decisions, nuisance-pair stability, and anchor-task retention, divided by its added parameters and measured inference cost.
4. Select groups under a predeclared parameter and latency budget. Allocate the final LoRA rank only to those groups. Keep the selection procedure fixed across seeds.
5. Train with action supervision on both members of each pair, plus a contrastive term that rewards the correct decision change for causal pairs and decision stability for nuisance pairs. Include an anchor-task retention term and a penalty for simulator-invalid actions.
6. Freeze the method and evaluate on the untouched final scenes with repeated simulator, selection, and training seeds.

Do not claim that the selected layers are a discovered "physics circuit." Selection is an empirical optimization result. Prior work found that causal localization does not necessarily identify the best location for a weight edit ([Hase et al.](https://arxiv.org/abs/2301.04213)).

## Primary metrics

1. **Counterfactual decision accuracy:** both members of a causal pair receive the simulator-correct decision.
2. **Causal sensitivity:** the decision changes when the optimal decision changes.
3. **Nuisance stability:** the decision stays correct and unchanged across irrelevant appearance changes.
4. **Closed-loop task success:** simulator rollout reaches the goal on unseen scenes.
5. **Constraints:** invalid-action rate, anchor-task retention, latency, memory, and energy per decision.

State the primary metric and a minimum useful effect before final evaluation. Report paired differences and uncertainty across scenes and training seeds. Do not report the best seed as the method result.

## Baselines that could disprove the idea

Keep the same base model, data, trainable-parameter budget, training tokens, and evaluation scenes wherever possible:

| Baseline | Question it answers |
| --- | --- |
| Frozen model and ordinary LoRA | Does any specialized editing help beyond standard tuning? |
| Ordinary LoRA trained on the *same paired data* | Is the method useful beyond simply collecting better examples? |
| Randomly selected layer groups at equal rank | Does intervention-based group selection matter? |
| Gradient-based LoRA initialization | Does the method beat a strong optimization baseline such as [LoRA-GA](https://arxiv.org/abs/2407.05000)? |
| Gradient-guided perturbation during LoRA | Does it beat [LoRA-GGPO](https://arxiv.org/abs/2502.14538) under the same budget? |
| IASA without causal-pair term | Does the causal objective matter? |
| IASA without nuisance-pair term | Does invariance matter? |
| IASA without selected layers | Is the layer-selection procedure doing useful work? |

The comparison must also address [CausalPhys](https://arxiv.org/abs/2606.05966), which already uses causal physical-reasoning data and fine-tuning. IASA's potential contribution is the **budgeted weight-selection mechanism plus paired action behavior**, if experiments show that these parts add value over paired-data LoRA.

## Data requirements

Build a replayable simulator before training. Each pair must record the base scene, single intervention, resulting state, simulator oracle decision, and why that decision changed or stayed the same. Include multi-step rollouts so the model cannot win by memorizing labels for single images.

Keep a separate test of real or independently sourced scenes if feasible. Simulator-only success supports a simulation claim. A physical-AI claim becomes stronger with camera-grounded evaluation and a later static-rig test. Actual drone flight belongs to a follow-on study after the model and its control boundaries are characterized.

## What would count as a strong result

At equal trainable-parameter and inference budgets, IASA would need a repeatable gain in held-out closed-loop success **and** better causal sensitivity without worse invalid-action rates or substantial anchor-skill loss. A Pareto improvement in success versus energy or latency would make the later onboard paper stronger.

If ordinary LoRA on the paired data matches IASA, the data design may still be a useful contribution; the weight-edit mechanism would not be supported. If neither improves closed-loop outcomes, stop expanding the model-compression work and diagnose the task and label design first.

## Two-paper sequence

**Paper 1 — method and causality:** IASA on Qwen3/Qwen3.5 with verified interventions, layer-budget selection, repeated-seed controls, and closed-loop simulation. This is the candidate JMIDS paper.

**Paper 2 — onboard compression:** Distill the best validated model into Qwen3.5-0.8B or 2B, quantize it, measure latency/energy on a named edge board, and test high-level decision making with a static rig and then supervised flight. The [future edge study](FUTURE_EDGE_QWEN_DRONE_STUDY.md) describes that stage. It is a separate claim and should not delay Paper 1 indefinitely.

## Immediate implementation order

1. Implement a simulator schema and paired intervention generator with oracle checks and split integrity tests.
2. Port model loading and tensor selection to Qwen3; log every matched and unmatched module.
3. Implement ordinary paired-data LoRA first. Establish its closed-loop baseline.
4. Implement layer probes and budgeted selection; compare against random selection.
5. Add the paired objective and ablations.
6. Freeze the design, run repeated seeds, and produce per-scene and aggregate result files.

This is a candidate for a meaningful research contribution, not a guarantee of a revolutionary result. The decisive question is whether the method beats the strong paired-data baseline on locked, physically consequential scenarios.
