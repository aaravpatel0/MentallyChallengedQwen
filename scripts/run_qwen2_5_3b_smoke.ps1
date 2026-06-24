python -m cognitive_weight_lab.perturb `
  --model Qwen/Qwen2.5-3B-Instruct `
  --profile profiles/adhd_like.yaml `
  --severity 1.0 `
  --output models/qwen2.5-3b-adhd-like

python -m cognitive_weight_lab.benchmark `
  --models Qwen/Qwen2.5-3B-Instruct models/qwen2.5-3b-adhd-like `
  --suite smoke `
  --out results/qwen2.5-3b-smoke.jsonl
