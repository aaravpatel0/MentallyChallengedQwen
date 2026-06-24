$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_XET = "1"
$env:PYTHONIOENCODING = "utf-8"

$Model = if ($env:CWL_EVAL_MODEL) { $env:CWL_EVAL_MODEL } else { "Qwen/Qwen2.5-3B-Instruct" }
$Tasks = if ($env:CWL_EVAL_TASKS) { $env:CWL_EVAL_TASKS } else { "hellaswag,arc_challenge,winogrande" }
$OutDir = if ($env:CWL_EVAL_OUT) { $env:CWL_EVAL_OUT } else { "results/official-lm-eval" }
$LimitArgs = @()

if ($env:CWL_EVAL_LIMIT) {
  $LimitArgs = @("--limit", $env:CWL_EVAL_LIMIT)
}

.\.benchvenv\Scripts\python -m lm_eval `
  --model hf `
  --model_args "pretrained=$Model,dtype=float16,trust_remote_code=True" `
  --tasks $Tasks `
  --device cuda:0 `
  --batch_size auto `
  --apply_chat_template `
  --output_path $OutDir `
  @LimitArgs
