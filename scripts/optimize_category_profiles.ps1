$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_XET = "1"

$BaseModel = if ($env:CWL_BASE_MODEL) { $env:CWL_BASE_MODEL } else { "Qwen/Qwen2.5-3B-Instruct" }
$Profiles = if ($env:CWL_OPT_PROFILES) {
  $env:CWL_OPT_PROFILES.Split(",")
} else {
  @(
    "profiles/dyslexia_like.yaml",
    "profiles/ocd_like.yaml",
    "profiles/adhd_like.yaml",
    "profiles/autism_like.yaml",
    "profiles/schizophrenia_like.yaml"
  )
}
$Severities = if ($env:CWL_OPT_SEVERITIES) {
  $env:CWL_OPT_SEVERITIES.Split(",")
} else {
  @("0.75", "1.0", "1.25", "1.5")
}
$Suites = if ($env:CWL_OPT_SUITES) {
  $env:CWL_OPT_SUITES.Split(",")
} else {
  @("traits", "cognitive", "challenge")
}

$RunId = if ($env:CWL_OPT_RUN_ID) { $env:CWL_OPT_RUN_ID } else { "focused" }
$ResultFiles = @()

foreach ($ProfilePath in $Profiles) {
  $ProfileName = [System.IO.Path]::GetFileNameWithoutExtension($ProfilePath)
  foreach ($Severity in $Severities) {
    $SeverityTag = $Severity.Replace(".", "_")
    $ModelOut = "models/optimized/qwen2.5-3b-$($ProfileName.Replace('_', '-'))-s$SeverityTag"

    python -m cognitive_weight_lab.perturb `
      --model $BaseModel `
      --profile $ProfilePath `
      --severity $Severity `
      --output $ModelOut

    foreach ($Suite in $Suites) {
      $Out = "results/optimization-$RunId-$($ProfileName)-s$SeverityTag-$Suite.jsonl"
      $ResultFiles += $Out
      python -m cognitive_weight_lab.benchmark `
        --suite $Suite `
        --models $BaseModel $ModelOut `
        --out $Out `
        --max-new-tokens 64
    }
  }
}

$SummaryOut = "results/optimization-$RunId-summary.csv"
$ComparisonOut = "results/optimization-$RunId-comparison.csv"

python -m cognitive_weight_lab.summarize `
  --inputs $ResultFiles `
  --out $SummaryOut

python -m cognitive_weight_lab.compare `
  --summary $SummaryOut `
  --out $ComparisonOut

python scripts\generate_benchmark_graphs.py `
  --summary $SummaryOut `
  --comparison $ComparisonOut `
  --out-dir "docs/benchmark-graphs/optimization-$RunId"

python scripts\report_optimization_winners.py `
  --comparison $ComparisonOut `
  --out "results/optimization-$RunId-winners.csv"
