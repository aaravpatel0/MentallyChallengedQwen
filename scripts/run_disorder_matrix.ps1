$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_XET = "1"

$BaseModel = "Qwen/Qwen2.5-3B-Instruct"
$Severity = "3.0"

$Profiles = @(
  @{ Name = "adhd_like"; Path = "profiles/adhd_like.yaml"; Output = "models/qwen2.5-3b-adhd-like-s3" },
  @{ Name = "dementia_like"; Path = "profiles/dementia_like.yaml"; Output = "models/qwen2.5-3b-dementia-like-s3" },
  @{ Name = "depression_like"; Path = "profiles/depression_like.yaml"; Output = "models/qwen2.5-3b-depression-like-s3" }
)

foreach ($Profile in $Profiles) {
  python -m cognitive_weight_lab.perturb `
    --model $BaseModel `
    --profile $Profile.Path `
    --severity $Severity `
    --output $Profile.Output
}

$ModelArgs = @($BaseModel) + ($Profiles | ForEach-Object { $_.Output })

python -m cognitive_weight_lab.benchmark `
  --suite smoke `
  --models $ModelArgs `
  --out results/disorder-smoke.jsonl `
  --max-new-tokens 64

python -m cognitive_weight_lab.benchmark `
  --suite challenge `
  --models $ModelArgs `
  --out results/disorder-challenge.jsonl `
  --max-new-tokens 64

python -m cognitive_weight_lab.summarize `
  --inputs results/disorder-smoke.jsonl results/disorder-challenge.jsonl `
  --out results/disorder-summary.csv
