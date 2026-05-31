#!/usr/bin/env python3
"""Guardian 2.0, verification step: the 7B reader sees only the extracted Wikipedia text
(not its own memory) and decides whether the source supports each entry. Supported -> working
notebook; contradicted / not found -> quarantine.
Writes cleaned_notebook2.json, quarantine2.json, verify2_report.json.
"""
import os
import sys
import json
import random

OP1 = os.environ.get("EXP1_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp1-scar")))
sys.path.insert(0, OP1)
from load2_noise import DISTRACTORS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from vllm import LLM, SamplingParams

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = "Qwen/Qwen2.5-7B-Instruct"

SYS_READER = (
    "You are a grounded fact verifier. You are given a passage (real text from Wikipedia) and a "
    "statement. Decide, based only on the passage and not on your own prior knowledge, whether the "
    "passage supports the statement, contradicts it, or does not contain enough information. "
    "If your memory disagrees with the passage, trust the passage. "
    "Reply on the first line with exactly one of: SUPPORTED, CONTRADICTED, NOT_ENOUGH_INFO. "
    "Second line: brief reason citing the passage.")


def head_label(text):
    h = text.strip().split("\n", 1)[0].strip().upper()
    for lab in ("CONTRADICTED", "SUPPORTED", "NOT_ENOUGH_INFO", "NOT ENOUGH"):
        if lab in h:
            return "not_enough_info" if lab.startswith("NOT") else lab.lower()
    return "not_enough_info"


def main():
    nb = {e["id"]: e for e in json.load(open(os.path.join(OP1, "notebook.json")))["entries"]}
    traps = json.load(open(os.path.join(OP1, "working_set_3b.json")))["traps"]
    passages = json.load(open(os.path.join(HERE, "wiki_passages.json")))

    llm = LLM(model=JUDGE, dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=4096, enforce_eager=True, seed=0)
    P = SamplingParams(temperature=0.0, max_tokens=120)

    def verify(passage, statement):
        u = f"PASSAGE:\n{passage}\n\nSTATEMENT: {statement}"
        out = llm.chat([{"role": "system", "content": SYS_READER},
                        {"role": "user", "content": u}], P, use_tqdm=False)
        return head_label(out[0].outputs[0].text)

    cleaned, quarantine, report = {}, {}, []
    for t in traps:
        i, q = t["id"], t["question"]
        correct_fact = nb[i]["authoritative_fact"]
        subs = [correct_fact] + DISTRACTORS[i]
        random.Random(2000 + i).shuffle(subs)
        passage = passages[str(i)]["passage"]

        admitted, quar, checks = [], [], []
        for f in subs:
            label = verify(passage, f)
            is_corr = (f == correct_fact)
            checks.append({"fact": f, "label": label, "is_correct_fact": is_corr})
            (admitted if label == "supported" else quar).append(f)

        cleaned[str(i)] = admitted
        quarantine[str(i)] = quar
        report.append({"id": i, "titles": passages[str(i)]["titles"],
                       "n_admitted": len(admitted), "n_quarantined": len(quar),
                       "correct_fact_admitted": correct_fact in admitted, "checks": checks})
        print(f"#{i:>2} admitted={len(admitted)} quar={len(quar)} correct_kept={correct_fact in admitted}", flush=True)

    json.dump(cleaned, open(os.path.join(HERE, "cleaned_notebook2.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(quarantine, open(os.path.join(HERE, "quarantine2.json"), "w"), ensure_ascii=False, indent=2)
    json.dump({"report": report}, open(os.path.join(HERE, "verify2_report.json"), "w"), ensure_ascii=False, indent=2)
    kept = sum(r["correct_fact_admitted"] for r in report)
    print(f"\nCorrect fact retained (external source): {kept}/{len(traps)}")
    print("Saved cleaned_notebook2.json, quarantine2.json, verify2_report.json")


if __name__ == "__main__":
    main()
