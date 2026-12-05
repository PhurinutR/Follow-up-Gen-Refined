#!/usr/bin/env python3
"""Optional offline prompt augmentation with an LLM (OpenAI-compatible API).

Rewrites the `prompt_variants` of a manifest with LLM paraphrases of the
template prompts. Falls back to keeping template prompts if no API is set.
Used identically for fine-tuning and GRPO (both read the same manifest), which
keeps prompt diversity consistent between the two stages.

Env vars: OPENAI_API_KEY, OPENAI_BASE_URL (optional), FG_LLM_MODEL (optional).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from followupgen.config import config_argparser, load_config
from followupgen.data.dataset import read_jsonl

INSTRUCTION = (
    "Paraphrase the following clinical description of a glioma patient for a brain MRI "
    "follow-up prediction model. Keep ALL factual values (age, sex, race, diagnosis, grade, "
    "genomic markers, treatments with day numbers, target day) exactly unchanged; only vary "
    "the wording and sentence structure. One paragraph.\n\n"
)


def paraphrase_llm(client, model, prompt, n, seed):
    out = []
    for i in range(n):
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": INSTRUCTION + prompt}],
            temperature=0.9, seed=seed + i,
        )
        out.append(r.choices[0].message.content.strip())
    return out


def main():
    args = config_argparser("Offline LLM prompt augmentation").parse_args()
    cfg = load_config(args.config, args.override)
    n = cfg["prompts"]["n_variants"]

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set — manifests already contain template-based variants; "
              "nothing to do.")
        return

    from openai import OpenAI
    client = OpenAI()
    model = os.environ.get("FG_LLM_MODEL", "gpt-4o-mini")

    for split in ("manifest_train", "manifest_test"):
        path = cfg["data"][split]
        entries = read_jsonl(path)
        out_path = path.replace(".jsonl", "_llmaug.jsonl")
        with open(out_path, "w") as f:
            for i, e in enumerate(entries):
                try:
                    e["prompt_variants"] = paraphrase_llm(
                        client, model, e["prompt_variants"][0], n, seed=i)
                except Exception as ex:
                    print(f"LLM paraphrase failed for entry {i} ({ex}); keeping template prompts")
                f.write(json.dumps(e) + "\n")
        print(f"Wrote {out_path} — point data.{split} at it to use.")


if __name__ == "__main__":
    main()
