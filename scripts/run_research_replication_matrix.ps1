param(
    [string]$BaseModel = "Qwen/Qwen2.5-3B-Instruct",
    [string]$Profiles = $(if ($env:CWL_RESEARCH_PROFILES) { $env:CWL_RESEARCH_PROFILES } else { "adhd_like,mania_like,ocd_like,autism_like" }),
    [string]$Severities = $(if ($env:CWL_RESEARCH_SEVERITIES) { $env:CWL_RESEARCH_SEVERITIES } else { "0.25,0.5,0.75" }),
    [string]$Seeds = $(if ($env:CWL_RESEARCH_SEEDS) { $env:CWL_RESEARCH_SEEDS } else { "100,101,102,103,104" }),
    [string]$Tasks = $(if ($env:CWL_RESEARCH_TASKS) { $env:CWL_RESEARCH_TASKS } else { "arc_challenge,piqa,openbookqa,winogrande" }),
    [int]$MaxSteps = $(if ($env:CWL_RESEARCH_MAX_STEPS) { [int]$env:CWL_RESEARCH_MAX_STEPS } else { 4000 }),
    [int]$GradAccum = $(if ($env:CWL_RESEARCH_GRAD_ACCUM) { [int]$env:CWL_RESEARCH_GRAD_ACCUM } else { 8 }),
    [double]$LearningRate = $(if ($env:CWL_RESEARCH_LR) { [double]$env:CWL_RESEARCH_LR } else { 2e-4 }),
    [int]$LoraRank = $(if ($env:CWL_RESEARCH_LORA_R) { [int]$env:CWL_RESEARCH_LORA_R } else { 4 }),
    [switch]$RawOnly
)

$ErrorActionPreference = "Stop"

$python = ".\.benchvenv\Scripts\python"
$profileList = $Profiles.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ }
$severityList = $Severities.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ }
$seedList = $Seeds.Split(",") | ForEach-Object { [int]$_.Trim() }
$taskList = $Tasks.Split(",") | ForEach-Object { $_.Trim().ToLowerInvariant() } | Where-Object { $_ }

foreach ($profile in $profileList) {
    $profilePath = "profiles\$profile.yaml"
    if (!(Test-Path $profilePath)) {
        throw "Profile not found: $profilePath"
    }

    foreach ($severity in $severityList) {
        $severitySlug = $severity.Replace(".", "_")
        $profileSlug = $profile.Replace("_", "-")

        foreach ($seed in $seedList) {
            $seedModel = "models\research-seeds\qwen2.5-3b-$profileSlug-s$severitySlug-seed$seed"

            if (!(Test-Path $seedModel)) {
                Write-Host "Creating seed checkpoint: $seedModel"
                & $python -m cognitive_weight_lab.perturb `
                    --model $BaseModel `
                    --profile $profilePath `
                    --severity $severity `
                    --seed $seed `
                    --output $seedModel `
                    --dtype float16
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            } else {
                Write-Host "Reusing seed checkpoint: $seedModel"
            }

            foreach ($task in $taskList) {
                Write-Host "Evaluating raw seed $profile s$severity seed$seed on $task"
                $env:CWL_EVAL_MODEL = $seedModel
                $env:CWL_EVAL_TASKS = $task
                $env:CWL_EVAL_OUT = "results\research-raw-qwen2.5-3b-$profileSlug-s$severitySlug-seed$seed-$task"
                .\scripts\run_official_lm_eval.ps1
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

                if ($RawOnly) {
                    continue
                }

                if ($task -eq "winogrande" -or $task -eq "hellaswag") {
                    Write-Host "Skipping LoRA training for unsupported task: $task"
                    continue
                }

                $taskSlug = $task.Replace("_", "-")
                $tunedModel = "models\research-tuned\qwen2.5-3b-$profileSlug-s$severitySlug-seed$seed-$taskSlug-lora-r$LoraRank"
                if (!(Test-Path $tunedModel)) {
                    Write-Host "Training $profile s$severity seed$seed on $task"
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
                            throw "Unsupported LoRA task '$task'."
                        }
                    }
                    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
                } else {
                    Write-Host "Reusing tuned checkpoint: $tunedModel"
                }

                Write-Host "Evaluating tuned $profile s$severity seed$seed on $task"
                $env:CWL_EVAL_MODEL = $tunedModel
                $env:CWL_EVAL_TASKS = $task
                $env:CWL_EVAL_OUT = "results\research-tuned-qwen2.5-3b-$profileSlug-s$severitySlug-seed$seed-$taskSlug-lora-r$LoraRank-$task"
                .\scripts\run_official_lm_eval.ps1
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
        }
    }
}

& $python scripts\collect_research_results.py
