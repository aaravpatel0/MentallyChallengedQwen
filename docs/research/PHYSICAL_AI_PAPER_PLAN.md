# Research plan: structured weight perturbations for physical-task adaptation

**Target:** Journal of Machine Intelligence and Data Science (JMIDS), plus a technical presentation for physical-AI and robotics teams.
**Status:** Study plan. No new-model or physical-AI results have been produced yet.

## One-sentence research question

Can carefully chosen, reproducible changes to a small language model's weights improve its ability to adapt to physical planning tasks, especially when objects, layouts, or dynamics differ from training?

This must be tested against ordinary fine-tuning and equally sized random weight changes. A newer model or a larger dataset alone is not a novel contribution.

## 1. Choose the models

| Role | Model | Why | Required work |
| --- | --- | --- | --- |
| Primary text-state experiment | [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Newer Qwen model with a conventional text-model workflow | Verify tensor targets, chat template, evaluation behavior, memory use, and LoRA training. Fix thinking/non-thinking mode for every run. |
| Historical replication | `Qwen/Qwen2.5-3B-Instruct` | Connects the new study to the existing pilot | Run the final, reduced comparison with identical task data and metrics. |
| Image-grounded extension | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Accepts visual inputs relevant to physical scenes | Build a separate model adapter: its architecture and multimodal processor differ from the current repo's Qwen2.5 text pipeline. |

Start with Qwen3-4B. Do not start the full matrix until a small compatibility test passes. Measure actual GPU memory and runtime before setting the final run count. The current research protocol mentions a 16 GB GPU, but this checkout did not expose a GPU for verification.

## 2. Define a narrow contribution

**Proposed method:** apply controlled perturbations to selected attention or MLP weight groups before LoRA adaptation. Name profiles by the operation (for example, `attention_jitter` or `mlp_gain`), not by human diagnoses. Record exactly which tensor names were edited, the magnitude of each change, and the random seed.

**Primary hypothesis:** a specified perturbation improves task success on held-out physical scenarios after the same amount of training as the unmodified model.

**Secondary hypothesis:** the improvement is larger under changed layouts or dynamics than on familiar scenarios, without increasing unsafe actions.

Relevant prior work includes [NEFTune](https://arxiv.org/abs/2310.05914), [adversarial weight perturbation](https://arxiv.org/abs/2004.05884), and studies of [fine-tuning instability](https://arxiv.org/abs/2002.06305). Review these before claiming novelty. The contribution must be the controlled initialization method, its comparison against strong controls, and evidence on physical-task outcomes.

## 3. Create physical-task data with verifiable answers

Build a small procedural simulator first. Each scenario should define a world state, goal, legal actions, transition rules, and objective success/failure conditions. Use two task families:

1. **Manipulation planning:** move, stack, push, or select a tool while respecting reach, stability, and collision constraints.
2. **Spatial navigation:** reach a target around obstacles while respecting movement limits and changing blocked paths.

Generate training examples from simulator states and successful trajectories. Include negative examples only when their failure reason can be checked by the simulator. Avoid treating unverified model-generated answers as ground truth.

For each example, store at least:

```text
scenario_id, generator_version, simulator_seed, task_family,
objects, geometry, dynamics, goal, action_space,
expert_action_or_plan, success_condition, split
```

Create separate splits before training:

- **Train:** ordinary combinations of objects, layouts, and dynamics.
- **Development:** distinct simulator seeds for choosing method settings.
- **Final test:** unseen combinations of object types, layouts, constraints, and dynamics. Lock this split before the confirmatory runs.

Include perturbations to the *environment* at evaluation time: moved obstacles, changed friction or reach limits, blocked routes, and failed actions. Those are physical-task changes, distinct from the proposed *model-weight* perturbations.

Use [KinDER](https://arxiv.org/abs/2604.25788) and [PhysBench](https://arxiv.org/abs/2501.16411) as references and external checks where their task formats fit. Existing benchmarks do not replace the need for a clearly defined, independently scored task in this study.

## 4. Run a controlled pilot

First validate the pipeline with a deliberately small run:

- One Qwen3-4B base checkpoint.
- Two mechanistic profiles and one magnitude each.
- Two perturbation seeds and two LoRA training seeds.
- A few hundred training scenarios per task family and a separate development set.
- Base model + LoRA, perturbation + LoRA, and magnitude-matched random-noise + LoRA.

The pilot is a software and feasibility check. Its scores should not be used as the paper's final evidence. Record wall time, peak memory, failures, and complete configurations.

**Proceed only when:** the simulator scores trajectories deterministically; all three conditions train and evaluate under the same budget; rerunning a saved seed produces the same result within documented numerical tolerance; and the tensor edit log confirms the intended layers were changed.

## 5. Freeze and run the confirmatory study

After the pilot, freeze the profiles, magnitudes, prompts, model revision, LoRA recipe, splits, primary outcome, and analysis script. One practical minimum design is:

| Condition | Replication |
| --- | --- |
| Unmodified Qwen3-4B + LoRA | 5 training seeds per task |
| Two selected structured profiles + LoRA | 5 weight seeds x 3 training seeds per profile and task |
| Magnitude-matched random weight noise + LoRA | 5 weight seeds x 3 training seeds per task |
| Unmodified model without LoRA | One fixed evaluation per task |

Run both task families on the same locked test scenarios. If compute is tight, reduce the number of profiles or task families **before** inspecting confirmatory test results. Do not choose a best seed and report it as a profile effect.

Use the same training examples, order-seed policy, trainable modules, token budget, checkpoint selection rule, and inference settings for matched conditions. Measure and match perturbation magnitude; otherwise any result could be caused by a larger edit rather than its structure.

**Primary outcome:** simulator task success on unseen combinations.
**Guardrails:** collision/constraint-violation rate and performance on familiar scenarios.
**Secondary outcomes:** recovery after an unexpected change, steps to completion, latency, and compute cost.

Report the paired difference in success on the same scenarios. Include confidence intervals that account for both scenario variation and training/weight seeds. Correct or clearly limit multiple tests. Show every run, not just winners.

## 6. Add the visual extension only after the text study works

Port the selected method to Qwen3.5-4B and render simulator scenes as images. Test whether the method still helps when the model must infer state from pixels. Keep the underlying scenario IDs matched between text-state and image-grounded evaluations.

The present code uses `AutoModelForCausalLM`, tokenizer-only input, and Qwen2.5-oriented tensor-name rules. Qwen3.5's vision encoder and hybrid language layers need explicit mapping and verification before any full-weight edit. Never silently count unmatched tensors as an applied profile.

If image-grounded results are strong, this extension is the clearest connection to physical-AI teams. Text-only planning results should be described as physical **reasoning or planning**, not as proof of real-world robot control.

## 7. Make the repository auditable

- Add a model compatibility test that lists targeted, matched, and unmatched tensors for each Qwen architecture.
- Make model names, paths, training seeds, perturbation seeds, and task settings explicit in a single run manifest.
- Save the exact model and dataset revisions, dependency versions, code commit, hardware, and command for each run.
- Save raw per-scenario outputs and simulator verdicts, not just aggregate CSV scores.
- Add a command that regenerates every table and figure from raw records.
- Release a versioned dataset, simulator, run manifests, and raw results where licenses permit.
- Add a repository license and citation file before an external release.

The current [pilot manuscript](RESEARCH_JOURNAL.md) and [replication protocol](RESEARCH_PROTOCOL.md) are starting points. Revise them after the new study design is frozen; do not copy their current winner-only conclusions into the new paper.

## 8. Paper and presentation package

**Working paper title:** *Structured Weight Perturbations for Robust Physical-Task Adaptation in Small Language Models*.

The paper should contain: a precise method, simulator/data construction, matched controls, locked evaluation, repeated-seed statistics, ablations by layer and edit magnitude, failure analysis, and reproducibility details. The main figure should show paired performance differences against unmodified LoRA across all seeds and scenario groups.

An eight-slide technical presentation can follow this order:

1. Physical task and why changed environments matter.
2. What this method changes in the model.
3. Simulator and held-out scenarios.
4. Experimental controls.
5. Task success and safety results with uncertainty.
6. A replay of one unseen scenario, with every model action and simulator verdict.
7. Failure cases, runtime, and limitations.
8. Reproduction link and the next experiment a robotics team could run.

For company outreach, provide a two-page technical summary and a short demo video or interactive replay alongside the paper. Target teams working on embodied reasoning, robot planning, simulation, or vision-language-action systems. Do not claim robot deployment or safety certification from simulator results.

## Decision gates

| Gate | Evidence needed | Decision |
| --- | --- | --- |
| Compatibility | Qwen3 loads, tensor targeting is verified, LoRA runs, memory is measured | Start data pilot |
| Data validity | Simulator replays and checks every recorded outcome; splits are disjoint | Freeze dataset generator |
| Method feasibility | Structured and control runs finish under identical budgets | Freeze confirmatory design |
| Research result | Repeated-seed effect and uncertainty are reported on locked scenarios | Write the paper around the actual result, including a negative result if necessary |
| Physical-AI extension | Qwen3.5 image pipeline is verified and evaluated on matched scenarios | Add multimodal claim and demo |

## Immediate next actions

1. Confirm available GPU VRAM or a cloud-compute budget.
2. Port the current perturbation code to Qwen3-4B and add tensor-target validation.
3. Implement a deterministic two-family scenario generator and simulator scorer.
4. Run the small pilot; use its runtime to size the confirmatory study.
5. Freeze the protocol and test set before the full run.

JMIDS includes AI, NLP, and neural networks in its [scope](https://jmids.avestia.com/aims). Check the current [author guidelines](https://www.avestia.com/guidelines/) when formatting the completed manuscript.
