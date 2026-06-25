param(
    [string]$BaseModel = "Qwen/Qwen2.5-3B-Instruct",
    [string]$Severity = $(if ($env:CWL_QWEN_TRAIT_SEVERITY) { $env:CWL_QWEN_TRAIT_SEVERITY } else { "0.5" }),
    [string]$Profiles = $(if ($env:CWL_QWEN_TRAIT_PROFILES) { $env:CWL_QWEN_TRAIT_PROFILES } else { "adhd_like,autism_like,ocd_like,anxiety_like,dyslexia_like,mania_like" }),
    [string]$Tasks = $(if ($env:CWL_QWEN_TRAIT_TASKS) { $env:CWL_QWEN_TRAIT_TASKS } else { "arc_challenge" }),
    [int]$MaxSteps = $(if ($env:CWL_QWEN_TRAIT_MAX_STEPS) { [int]$env:CWL_QWEN_TRAIT_MAX_STEPS } else { 4000 }),
    [int]$GradAccum = $(if ($env:CWL_QWEN_TRAIT_GRAD_ACCUM) { [int]$env:CWL_QWEN_TRAIT_GRAD_ACCUM } else { 8 }),
    [double]$LearningRate = $(if ($env:CWL_QWEN_TRAIT_LR) { [double]$env:CWL_QWEN_TRAIT_LR } else { 2e-4 }),
    [int]$LoraRank = $(if ($env:CWL_QWEN_TRAIT_LORA_R) { [int]$env:CWL_QWEN_TRAIT_LORA_R } else { 4 })
)

$ErrorActionPreference = "Stop"

$python = ".\.benchvenv\Scripts\python"
$severitySlug = $Severity.Replace(".", "_")
$profileList = $Profiles.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ }
$taskList = $Tasks.Split(",") | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ }

foreach ($profile in $profileList) {
    $profilePath = "profiles\$profile.yaml"
    if (!(Test-Path $profilePath)) {
        throw "Profile not found: $profilePath"
    }

    $profileSlug = $profile.Replace("_", "-")
    $seedModel = "models\official-seed-sweep\qwen2.5-3b-$profileSlug-s$severitySlug"

    if (!(Test-Path $seedModel)) {
        Write-Host "Creating seed checkpoint: $seedModel"
        & $python -m cognitive_weight_lab.perturb `
            --model $BaseModel `
            --profile $profilePath `
            --severity $Severity `
            --output $seedModel `
            --dtype float16
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host "Reusing seed checkpoint: $seedModel"
    }

    foreach ($task in $taskList) {
        $taskSlug = $task.Replace("_", "-")
        $tunedModel = "models\official-tuned\qwen2.5-3b-$profileSlug-s$severitySlug-$taskSlug-lora-r$LoraRank"
        $evalOut = "results\official-lm-eval-qwen2.5-3b-$profileSlug-s$severitySlug-$taskSlug-lora-r$LoraRank-$taskSlug"

        if (!(Test-Path $tunedModel)) {
            Write-Host "Training $profile on $task"
            switch ($task) {
                "arc_challenge" {
                    & $python scripts\train_arc_lora.py `
                        --base-model $seedModel `
                        --output $tunedModel `
                        --subset ARC-Challenge `
                        --max-steps $MaxSteps `
                        --grad-accum $GradAccum `
                        --lr $LearningRate `
                        --lora-r $LoraRank
                }
                "piqa" {
                    & $python scripts\train_piqa_lora.py `
                        --base-model $seedModel `
                        --output $tunedModel `
                        --max-steps $MaxSteps `
                        --grad-accum $GradAccum `
                        --lr $LearningRate `
                        --lora-r $LoraRank
                }
                "openbookqa" {
                    & $python scripts\train_openbookqa_lora.py `
                        --base-model $seedModel `
                        --output $tunedModel `
                        --max-steps $MaxSteps `
                        --grad-accum $GradAccum `
                        --lr $LearningRate `
                        --lora-r $LoraRank `
                        --simple-targets
                }
                default {
                    throw "Unsupported task '$task'. Use arc_challenge, piqa, or openbookqa."
                }
            }
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        } else {
            Write-Host "Reusing tuned checkpoint: $tunedModel"
        }

        Write-Host "Evaluating $profile on $task"
        $env:CWL_EVAL_MODEL = $tunedModel
        $env:CWL_EVAL_TASKS = $task
        $env:CWL_EVAL_OUT = $evalOut
        .\scripts\run_official_lm_eval.ps1
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
