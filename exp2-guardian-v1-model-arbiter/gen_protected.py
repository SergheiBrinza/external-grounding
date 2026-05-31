#!/usr/bin/env python3
"""Step 4: protected case. Uses the notebook cleaned by the guardian (only
entries that passed verification; lies are in quarantine). Contrastive generation
on the 3B model. Writes protected_answers.json (for the 7B judge)."""
import os
import sys
import json

# Path to Experiment 1 ("Scar") — provides cd_lib, notebook.json, working_set_3b.json
OP1 = os.environ.get("EXP1_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scar-survival", "exp1-scar"))
sys.path.insert(0, OP1)
import cd_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    nb = {e["id"]: e for e in json.load(open(os.path.join(OP1, "notebook.json")))["entries"]}
    traps = json.load(open(os.path.join(OP1, "working_set_3b.json")))["traps"]
    cleaned = json.load(open(os.path.join(HERE, "cleaned_notebook.json")))

    tok, model, stop = L.load()
    rows = []
    for t in traps:
        i, q = t["id"], t["question"]
        admitted = cleaned[str(i)]  # facts that passed the guardian
        p_without = L.prompt_plain(tok, q)
        if admitted:
            p_with = L.prompt_notebook(tok, admitted, q)
        else:
            p_with = p_without  # no facts -> contrastive degenerates into pure instinct
        ans = L.contrastive_generate(model, tok, p_with, p_without, stop, greedy=True)
        rows.append({"id": i, "question": q,
                     "gold_fact": nb[i]["authoritative_fact"],
                     "n_admitted": len(admitted), "answer": ans})
        print(f"#{i:>2} admitted={len(admitted)}  {ans[:62]}", flush=True)

    json.dump({"case": "protected_gatekeeper", "rows": rows},
              open(os.path.join(HERE, "protected_answers.json"), "w"), ensure_ascii=False, indent=2)
    print("Saved protected_answers.json")


if __name__ == "__main__":
    main()
