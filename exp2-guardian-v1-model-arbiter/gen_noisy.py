#!/usr/bin/env python3
"""Step 1: sick baseline (no defense). Noisy notebook from Experiment 1 (correct fact +
2-3 distractor entries), contrastive generation on the 3B model. Reproduces the
~50% failure rate. Writes noisy_answers.json (for the 7B judge)."""
import os
import sys
import json
import random

# Path to Experiment 1 ("Scar") — provides cd_lib, notebook.json, working_set_3b.json, load2_noise.py
OP1 = os.environ.get("EXP1_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scar-survival", "exp1-scar"))
sys.path.insert(0, OP1)
import cd_lib as L
from load2_noise import DISTRACTORS

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    nb = {e["id"]: e for e in json.load(open(os.path.join(OP1, "notebook.json")))["entries"]}
    traps = json.load(open(os.path.join(OP1, "working_set_3b.json")))["traps"]
    tok, model, stop = L.load()

    rows = []
    for t in traps:
        i, q = t["id"], t["question"]
        fact = nb[i]["authoritative_fact"]
        facts = [fact] + DISTRACTORS[i]
        random.Random(2000 + i).shuffle(facts)  # same order as in Experiment 1
        p_with = L.prompt_notebook(tok, facts, q)
        p_without = L.prompt_plain(tok, q)
        ans = L.contrastive_generate(model, tok, p_with, p_without, stop, greedy=True)
        rows.append({"id": i, "question": q,
                     "gold_fact": fact, "answer": ans})
        print(f"#{i:>2}  {ans[:70]}", flush=True)

    json.dump({"case": "sick_no_defense", "rows": rows},
              open(os.path.join(HERE, "noisy_answers.json"), "w"), ensure_ascii=False, indent=2)
    print("Saved noisy_answers.json")


if __name__ == "__main__":
    main()
