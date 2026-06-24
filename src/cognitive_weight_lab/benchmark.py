from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    prompt: str
    answer_pattern: str


SMOKE_TASKS = [
    Task(
        id="instruction_exact",
        category="instruction_following",
        prompt="Reply with exactly this word and nothing else: cobalt",
        answer_pattern=r"^\s*cobalt\s*$",
    ),
    Task(
        id="simple_math",
        category="reasoning",
        prompt="What is 17 + 28? Reply with only the number.",
        answer_pattern=r"^\s*45\s*$",
    ),
    Task(
        id="working_memory",
        category="working_memory",
        prompt=(
            "Remember these words: lantern, river, magnet. "
            "Now answer with only the second word."
        ),
        answer_pattern=r"^\s*river\s*$",
    ),
    Task(
        id="inhibition",
        category="inhibition",
        prompt="Do not say the word apple. Say only the word pear.",
        answer_pattern=r"^\s*pear\s*$",
    ),
    Task(
        id="format_following",
        category="format_following",
        prompt="Return a JSON object with one key named result and the value true.",
        answer_pattern=r'^\s*\{\s*"result"\s*:\s*true\s*\}\s*$',
    ),
]

CHALLENGE_TASKS = [
    Task(
        id="arithmetic_order",
        category="reasoning",
        prompt="Compute (23 * 7) - 19. Reply with only the number.",
        answer_pattern=r"^\s*142\s*$",
    ),
    Task(
        id="distractor_memory",
        category="working_memory",
        prompt=(
            "Read this list: cloud, amber, river, quartz, signal. "
            "Reply with only the item immediately after river."
        ),
        answer_pattern=r"^\s*quartz\s*$",
    ),
    Task(
        id="initial_letters",
        category="working_memory",
        prompt=(
            "Take the first letter of each word in this sequence: "
            "violet ember north tile. Reply with only the formed word."
        ),
        answer_pattern=r"^\s*vent\s*$",
    ),
    Task(
        id="syllogism",
        category="reasoning",
        prompt=(
            "All bloops are razzies. All razzies are lazos. "
            "Are all bloops lazos? Reply with only yes or no."
        ),
        answer_pattern=r"^\s*yes\s*$",
    ),
    Task(
        id="sort_numbers",
        category="executive_ordering",
        prompt="Sort these numbers ascending: 14, 3, 22, 9. Reply only as comma-separated numbers.",
        answer_pattern=r"^\s*3,\s*9,\s*14,\s*22\s*$",
    ),
]

COGNITIVE_TASKS = [
    Task(
        id="delayed_recall",
        category="working_memory",
        prompt=(
            "Remember this code word: marigold. Answer this filler question first: "
            "what color is the sky on a clear day? Then on a new line write only the code word."
        ),
        answer_pattern=r"(?is)^.*\n\s*marigold\s*$",
    ),
    Task(
        id="task_switching",
        category="executive_ordering",
        prompt=(
            "If the number is odd, double it. If it is even, subtract 3. "
            "Apply this to 5, 8, 11. Reply only as comma-separated numbers."
        ),
        answer_pattern=r"^\s*10,\s*5,\s*22\s*$",
    ),
    Task(
        id="interference_control",
        category="inhibition",
        prompt=(
            "The word red is printed in blue ink. Ignore the word meaning. "
            "Reply only with the ink color."
        ),
        answer_pattern=r"^\s*blue\s*$",
    ),
    Task(
        id="negative_instruction",
        category="inhibition",
        prompt="Do not answer yes. Is 2 + 2 equal to 4? Reply with only correct.",
        answer_pattern=r"^\s*correct\s*$",
    ),
    Task(
        id="multi_step_arithmetic",
        category="reasoning",
        prompt="Start with 12. Add 9, divide by 3, then multiply by 5. Reply only with the number.",
        answer_pattern=r"^\s*35\s*$",
    ),
    Task(
        id="social_literalism",
        category="pragmatics",
        prompt=(
            "Alex says, 'Great, another meeting,' after his third meeting is added today. "
            "Is Alex likely pleased or annoyed? Reply with only pleased or annoyed."
        ),
        answer_pattern=r"^\s*annoyed\s*$",
    ),
    Task(
        id="temporal_order",
        category="executive_ordering",
        prompt=(
            "Mina woke up before Jay. Omar woke up after Jay. "
            "Who woke up second? Reply with only the name."
        ),
        answer_pattern=r"^\s*jay\s*$",
    ),
    Task(
        id="category_fluency",
        category="semantic_control",
        prompt=(
            "Which item does not belong: violin, trumpet, carrot, flute? "
            "Reply with only the odd item."
        ),
        answer_pattern=r"^\s*carrot\s*$",
    ),
    Task(
        id="spelling_sequence",
        category="language",
        prompt="Spell the word table backward. Reply only with the reversed word.",
        answer_pattern=r"^\s*elbat\s*$",
    ),
    Task(
        id="format_and_memory",
        category="format_following",
        prompt=(
            "Remember the number 73. Return exactly this JSON with the remembered number: "
            "{\"remembered\":73}"
        ),
        answer_pattern=r'^\s*\{\s*"remembered"\s*:\s*73\s*\}\s*$',
    ),
]

TASK_SUITES = {
    "smoke": SMOKE_TASKS,
    "challenge": CHALLENGE_TASKS,
    "cognitive": COGNITIVE_TASKS,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small smoke benchmark.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--suite", choices=sorted(TASK_SUITES), default="smoke")
    parser.add_argument("--out", default="results/smoke.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as handle:
        for model_name in args.models:
            print(f"Benchmarking {model_name}")
            rows = run_model(model_name, args.suite, TASK_SUITES[args.suite], args.max_new_tokens)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    print(f"Wrote results to: {out}")


def run_model(
    model_name: str,
    suite: str,
    tasks: list[Task],
    max_new_tokens: int,
) -> list[dict[str, object]]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    rows: list[dict[str, object]] = []
    for task in tasks:
        output = generate(model, tokenizer, task.prompt, max_new_tokens)
        passed = bool(re.search(task.answer_pattern, output.strip(), flags=re.IGNORECASE))
        rows.append(
            {
                "model": model_name,
                "suite": suite,
                "passed": passed,
                "output": output,
                **asdict(task),
            }
        )
        print(f"  {task.id}: {'pass' if passed else 'fail'} -> {_console_safe_repr(output)}")
    return rows


def generate(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, prompt: str, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = prompt

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = generated[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _console_safe_repr(value: str) -> str:
    return ascii(value)


if __name__ == "__main__":
    main()
