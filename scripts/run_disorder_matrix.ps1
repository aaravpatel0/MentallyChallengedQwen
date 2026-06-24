$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_XET = "1"

$BaseModel = "Qwen/Qwen2.5-3B-Instruct"
$Severity = if ($env:CWL_SEVERITY) { $env:CWL_SEVERITY } else { "2.0" }

$Profiles = Get-ChildItem profiles -Filter "*_like.yaml" |
  Sort-Object Name |
  ForEach-Object {
    $Name = [System.IO.Path]::GetFileNameWithoutExtension($_.Name)
    @{
      Name = $Name
      Path = $_.FullName
      Output = "models/qwen2.5-3b-$($Name.Replace('_', '-'))-s$($Severity.Replace('.', '_'))"
    }
  }

foreach ($Profile in $Profiles) {
  python -m cognitive_weight_lab.perturb `
    --model $BaseModel `
    --profile $Profile.Path `
    --severity $Severity `
    --output $Profile.Output
}

$ModelArgs = @($BaseModel) + ($Profiles | ForEach-Object { $_.Output })
$ResultFiles = @()

foreach ($Suite in @("smoke", "challenge", "cognitive", "traits")) {
  $Out = "results/disorder-$Suite-s$($Severity.Replace('.', '_')).jsonl"
  $ResultFiles += $Out
  python -m cognitive_weight_lab.benchmark `
    --suite $Suite `
    --models $ModelArgs `
    --out $Out `
    --max-new-tokens 64
}

$SummaryOut = "results/disorder-summary-s$($Severity.Replace('.', '_')).csv"
$ComparisonOut = "results/disorder-comparison-s$($Severity.Replace('.', '_')).csv"

python -m cognitive_weight_lab.summarize `
  --inputs $ResultFiles `
  --out $SummaryOut

python -m cognitive_weight_lab.compare `
  --summary $SummaryOut `
  --out $ComparisonOut

python scripts\generate_benchmark_graphs.py `
  --summary $SummaryOut `
  --comparison $ComparisonOut `
  --out-dir docs\benchmark-graphs
