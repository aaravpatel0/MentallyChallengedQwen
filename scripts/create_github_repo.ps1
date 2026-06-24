param(
  [string]$Name = "cognitive-weight-lab",
  [string]$Description = "Controlled weight perturbation experiments for local language models."
)

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
  throw "GitHub CLI is not installed. Install gh, run 'gh auth login', then rerun this script."
}

gh auth status
gh repo create $Name --private --source . --remote origin --push --description $Description
