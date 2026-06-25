# Official Benchmark Results

These artifacts summarize official `lm-evaluation-harness` runs for the Qwen trait-seeded checkpoints.

## Skill Winners

![Qwen trait skill winners](qwen_trait_skill_winners.svg)

Source table: [`qwen_trait_skill_winners.csv`](qwen_trait_skill_winners.csv)

## ARC Trait Refinement

![Qwen ARC trait refinement](qwen_arc_trait_refinement.svg)

Source table: [`arc_challenge_lora_results.csv`](arc_challenge_lora_results.csv)

## Mania Severity Sweep

![Qwen mania severity sweep](qwen_mania_severity_sweep.svg)

Source table: [`qwen_mania_severity_sweep.csv`](qwen_mania_severity_sweep.csv)

## Base-LoRA Controls

![Qwen base-LoRA controls](qwen_base_lora_controls.svg)

Source table: [`qwen_base_lora_controls.csv`](qwen_base_lora_controls.csv)

## Task Tables

- [`piqa_lora_results.csv`](piqa_lora_results.csv)
- [`openbookqa_lora_results.csv`](openbookqa_lora_results.csv)
- [`arc_challenge_lora_results.csv`](arc_challenge_lora_results.csv)
- [`qwen_mania_severity_sweep.csv`](qwen_mania_severity_sweep.csv)
- [`qwen_base_lora_controls.csv`](qwen_base_lora_controls.csv)

## Interpretation

The strongest Qwen results are task-specific supervised LoRA refinements seeded from disorder-inspired weight perturbations. They are useful for comparing engineered profile behavior, not for making clinical claims.
