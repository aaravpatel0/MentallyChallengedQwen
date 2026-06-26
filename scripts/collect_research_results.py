from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


METRIC_SUFFIX = ",none"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect lm-evaluation-harness JSON outputs into research CSV tables."
    )
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="docs/research/official_results_all.csv")
    parser.add_argument("--claims-out", default="docs/research/qwen_trait_claims.csv")
    args = parser.parse_args()

    rows = collect_results(Path(args.results_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, rows)

    claims = build_qwen_claim_table(rows)
    claims_out = Path(args.claims_out)
    claims_out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(claims_out, claims)

    print(f"Wrote {len(rows)} metric rows to: {out}")
    print(f"Wrote {len(claims)} Qwen claim rows to: {claims_out}")


def collect_results(results_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(results_dir.rglob("results_*.json")):
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        model_id = _model_id(payload, path)
        run_id = _run_id(path)
        model_family = _model_family(model_id)
        variant = _variant(model_id, run_id)
        profile = _profile(variant)
        severity = _severity(variant)
        seed = _seed(variant)
        adapter_task = _adapter_task(variant, run_id)
        for task, metrics in payload.get("results", {}).items():
            sample_len = str(metrics.get("sample_len", payload.get("n-samples", {}).get(task, "")))
            for key, value in sorted(metrics.items()):
                if not key.endswith(METRIC_SUFFIX) or key.endswith(f"_stderr{METRIC_SUFFIX}"):
                    continue
                metric = key.removesuffix(METRIC_SUFFIX)
                stderr = metrics.get(f"{metric}_stderr{METRIC_SUFFIX}", "")
                score = float(value)
                stderr_float = float(stderr) if stderr != "" else 0.0
                rows.append(
                    {
                        "run_id": run_id,
                        "result_path": str(path).replace("\\", "/"),
                        "model_id": model_id,
                        "model_family": model_family,
                        "variant": variant,
                        "profile": profile,
                        "severity": severity,
                        "seed": seed,
                        "adapter_task": adapter_task,
                        "task": task,
                        "metric": metric,
                        "score": f"{score:.6f}",
                        "stderr": f"{stderr_float:.6f}" if stderr != "" else "",
                        "ci95_low": f"{score - 1.96 * stderr_float:.6f}" if stderr != "" else "",
                        "ci95_high": f"{score + 1.96 * stderr_float:.6f}" if stderr != "" else "",
                        "samples": sample_len,
                        "eval_date": str(payload.get("date", "")),
                    }
                )
    return rows


def build_qwen_claim_table(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    baselines: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        if row["model_family"] == "qwen2.5-3b" and row["variant"] == "baseline":
            baselines[(row["task"], row["metric"])] = row

    claims: list[dict[str, str]] = []
    for row in rows:
        if row["model_family"] != "qwen2.5-3b" or row["variant"] == "baseline":
            continue
        baseline = baselines.get((row["task"], row["metric"]))
        if not baseline:
            continue
        score = float(row["score"])
        baseline_score = float(baseline["score"])
        stderr = float(row["stderr"] or 0.0)
        baseline_stderr = float(baseline["stderr"] or 0.0)
        combined_stderr = (stderr**2 + baseline_stderr**2) ** 0.5
        delta = score - baseline_score
        z_like = delta / combined_stderr if combined_stderr else 0.0
        claims.append(
            {
                "variant": row["variant"],
                "profile": row["profile"],
                "severity": row["severity"],
                "seed": row["seed"],
                "adapter_task": row["adapter_task"],
                "task": row["task"],
                "metric": row["metric"],
                "score": row["score"],
                "baseline": baseline["score"],
                "delta": f"{delta:+.6f}",
                "combined_stderr": f"{combined_stderr:.6f}",
                "z_like": f"{z_like:.2f}",
                "samples": row["samples"],
                "result_path": row["result_path"],
            }
        )
    return sorted(
        claims,
        key=lambda row: (row["task"], row["metric"], -float(row["delta"]), row["variant"]),
    )


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _model_id(payload: dict[str, Any], path: Path) -> str:
    model_name = str(payload.get("model_name") or "")
    if model_name:
        return model_name
    model_args = str(payload.get("config", {}).get("model_args") or "")
    match = re.search(r"pretrained=([^,]+)", model_args)
    if match:
        return match.group(1)
    parent = path.parent.name
    return parent.replace("__", "/")


def _run_id(path: Path) -> str:
    parts = path.parts
    try:
        index = parts.index("results")
        return parts[index + 1]
    except (ValueError, IndexError):
        return path.parent.name


def _model_family(model_id: str) -> str:
    normalized = model_id.replace("\\", "/").lower()
    dotted = normalized.replace("_", ".")
    if "qwen2.5-3b" in dotted or "qwen/qwen2.5-3b-instruct" in dotted:
        return "qwen2.5-3b"
    if "deepseek-r1-distill-qwen-1.5b" in dotted:
        return "deepseek-r1-distill-qwen-1.5b"
    return "other"


def _variant(model_id: str, run_id: str) -> str:
    text = f"{model_id} {run_id}".lower()
    if "qwen/qwen2.5-3b-instruct" in text or "deepseek-ai/deepseek-r1-distill-qwen-1.5b" in text:
        if "lora" not in text and "-like" not in text:
            return "baseline"
    for profile in _profile_names():
        aliases = {profile, profile.replace("_", "-"), profile.removesuffix("_like")}
        if any(alias in text for alias in aliases):
            return _clean_variant(text, profile)
    if "lora" in text:
        return "base_lora"
    return "baseline"


def _clean_variant(text: str, profile: str) -> str:
    severity = _severity(text)
    seed = _seed(text)
    adapter = _adapter_task(text, text)
    bits = [profile]
    if severity:
        bits.append(f"s{severity}")
    if seed:
        bits.append(f"seed{seed}")
    if adapter:
        bits.append(f"{adapter}_lora")
    elif "lora" in text:
        bits.append("lora")
    return "_".join(bits)


def _profile(variant: str) -> str:
    for profile in _profile_names():
        aliases = {profile, profile.replace("_", "-"), profile.removesuffix("_like")}
        if any(alias in variant for alias in aliases):
            return profile
    return "baseline" if variant == "baseline" else ""


def _profile_names() -> tuple[str, ...]:
    return (
        "adhd_like",
        "autism_like",
        "ocd_like",
        "anxiety_like",
        "dyslexia_like",
        "mania_like",
        "dementia_like",
        "depression_like",
        "insomnia_like",
        "panic_like",
        "ptsd_like",
        "schizophrenia_like",
        "substance_impairment_like",
    )


def _severity(text: str) -> str:
    normalized = text.replace("-", "_")
    match = re.search(r"s(\d+(?:[_.]\d+)?)", normalized)
    return match.group(1).replace("_", ".") if match else ""


def _seed(text: str) -> str:
    match = re.search(r"seed(\d+)", text)
    return match.group(1) if match else ""


def _adapter_task(variant: str, run_id: str) -> str:
    text = f"{variant} {run_id}".lower().replace("-", "_")
    for task in ("arc_challenge", "openbookqa", "piqa"):
        if f"{task}_lora" in text or f"{task}_lora" in text.replace("__", "_"):
            return task
    if "arc_lora" in text:
        return "arc_challenge"
    return ""


if __name__ == "__main__":
    main()
