"""
Inspect GPT-2 base model outputs under the current task prompt format:
1) next-token prediction at the end of the prompt
2) greedy completion via `generate(do_sample=False)`

This is a runnable script (not a pytest test).
"""

from __future__ import annotations

import argparse

from sft_rl_circuits.tasks import formatting, rules


def _default_prompt() -> str:
    rule_text = "Add all numbers greater than 4."
    cards = [
        rules.Card(color=rules.Color.RED, value=4),
        rules.Card(color=rules.Color.YELLOW, value=6),
        rules.Card(color=rules.Color.GREEN, value=7),
        rules.Card(color=rules.Color.GREEN, value=9),
        rules.Card(color=rules.Color.BLUE, value=8),
        rules.Card(color=rules.Color.BLUE, value=4),
    ]

    base = formatting.build_prompt(rule_text, cards)
    instructions = formatting.build_output_format_instructions(
        response_type=rules.ResponseType.NUMERIC, classification_labels=None
    )
    return f"{base}{instructions}\n\n{formatting.ANSWER_CUE}\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect GPT-2 next-token prediction vs greedy completion on a fixed prompt."
    )
    parser.add_argument("--model", default="openai-community/gpt2", help="HF model name or path")
    parser.add_argument("--device", default="cpu", help="Torch device string (cpu, cuda, mps)")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k tokens to print")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Tokens to generate")
    parser.add_argument(
        "--prompt",
        default=_default_prompt(),
        help="Prompt string (defaults to the provided Rule/Cards/Answer example).",
    )
    return parser.parse_args()


def _ensure_pad_token(tokenizer, model) -> None:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id


def main() -> int:
    args = parse_args()

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Install torch + transformers to run this script.") from exc

    prompt = args.prompt
    print("=== Prompt ===")
    print(prompt)
    print()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    _ensure_pad_token(tokenizer, model)

    device = args.device
    model.to(device)
    model.eval()

    # 1) Next-token prediction
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits[0, -1]  # distribution for the next token
        probs = torch.softmax(logits, dim=-1)
        topk = max(1, int(args.top_k))
        values, indices = torch.topk(probs, k=min(topk, probs.shape[-1]))

    print("=== Next Token (top-k) ===")
    for rank, (p, token_id) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
        token_text = tokenizer.decode([token_id])
        print(f"{rank:2d}. id={token_id:5d}  p={p:.6f}  token={token_text!r}")
    print()

    # 2) Greedy completion
    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=int(args.max_new_tokens),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
    prompt_len = inputs["input_ids"].shape[1]
    new_token_ids = gen_ids[0, prompt_len:]
    first_new_id = int(new_token_ids[0].item()) if new_token_ids.numel() else None
    first_new_token = tokenizer.decode([first_new_id]) if first_new_id is not None else None

    print("=== Completion (greedy) ===")
    print(f"first_new_token_id={first_new_id}  first_new_token={first_new_token!r}")
    print("--- full decoded ---")
    print(decoded)
    print("--- suffix after prompt (best-effort) ---")
    if decoded.startswith(prompt):
        print(decoded[len(prompt) :])
    else:
        print("(decoded text did not start with the exact prompt; showing full decoded above)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

