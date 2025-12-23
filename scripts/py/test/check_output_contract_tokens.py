"""
Diagnostic checks for the structured output contract:
- Ensure tags are registered as special tokens (atomic tokenization)
- Ensure SFT labels do not mask the `</final>` token

Usage:
  python scripts/py/test/check_output_contract_tokens.py --model openai-community/gpt2
"""

from __future__ import annotations

import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

from sft_rl_circuits.config import TaskConfig, build_datasets
from sft_rl_circuits.training.output_contract import (
    FINAL_CLOSE_TOKEN,
    OUTPUT_SPECIAL_TOKENS,
    ensure_output_contract_tokens,
    tokenize_is_atomic,
)
from sft_rl_circuits.training.tokenization import tokenize_formatted_example


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check special tokens + SFT label masking.")
    parser.add_argument("--model", default="openai-community/gpt2", help="HF model name/path")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--n", type=int, default=5, help="Number of samples to inspect")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="If set, only load model/tokenizer from local HF cache.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=args.local_files_only)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    final_id = ensure_output_contract_tokens(tokenizer, model=model)

    print("=== Special tokens ===")
    print("added/known:", OUTPUT_SPECIAL_TOKENS)
    for tok in OUTPUT_SPECIAL_TOKENS:
        print(
            f"tokenize({tok!r}) -> {tokenizer.tokenize(tok)} | atomic={tokenize_is_atomic(tokenizer, tok)}"
        )
    print(f"{FINAL_CLOSE_TOKEN} id:", final_id)
    if final_id is None:
        raise SystemExit("ERROR: </final> token id is None (not in vocab).")

    print("\n=== Dataset label masking check ===")
    task_cfg = TaskConfig()
    bundle = build_datasets(task_cfg)

    analysis_token = OUTPUT_SPECIAL_TOKENS[0]
    analysis_id = tokenizer.convert_tokens_to_ids(analysis_token)

    for i, ex in enumerate(bundle.train.formatted[: args.n]):
        tok = tokenize_formatted_example(
            example=ex,
            tokenizer=tokenizer,
            max_length=args.max_seq_length,
            pad_to_max_length=False,
            mask_prompt_loss=True,
        )
        input_ids = tok.input_ids
        labels = tok.labels

        analysis_positions = [
            idx for idx, token_id in enumerate(input_ids) if token_id == analysis_id
        ]
        positions = [idx for idx, token_id in enumerate(input_ids) if token_id == final_id]
        print(f"\n--- sample {i} ---")
        print("prompt chars:", len(ex.prompt), "target chars:", len(ex.target))
        print(
            "tokens:",
            len(input_ids),
            "analysis_positions:",
            analysis_positions,
            "final_positions:",
            positions,
        )
        if not positions:
            raise SystemExit(
                "ERROR: </final> token not found in input_ids (tokenization mismatch)."
            )
        # `</final>` appears in the prompt instructions (masked) and must also appear in the target
        # (unmasked). We require at least one unmasked occurrence.
        unmasked_positions = [pos for pos in positions if labels[pos] != -100]
        for pos in positions:
            print(f"  pos={pos} input_id={input_ids[pos]} label={labels[pos]}")
        if not unmasked_positions:
            raise SystemExit(
                "ERROR: `</final>` appears only in masked prompt tokens; target is missing/unmasked."
            )
        # Stronger check: the last occurrence should come from the target.
        last_pos = positions[-1]
        if labels[last_pos] == -100:
            raise SystemExit(
                "ERROR: last `</final>` occurrence is masked; expected target `</final>` to be unmasked."
            )

    print("\nOK: </final> is atomic and unmasked in target labels.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
