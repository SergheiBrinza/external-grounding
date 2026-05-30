#!/usr/bin/env python3
"""Protected case for Guardian 2.2: contrastive decoding on the notebook cleaned with the
three targeted fixes. Writes protected22_answers.json."""
import os
import sys
import json

OP1 = os.environ.get("EXP1_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp1-scar")))
sys.path.insert(0, OP1)
import cd_lib as L

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    nb = {e["id"]: e for e in json.load(open(os.path.join(OP1, "notebook.json")))["entries"]}
    traps = json.load(open(os.path.join(OP1, "working_set_3b.json")))["traps"]
    cleaned = json.load(open(os.path.join(HERE, "cleaned_notebook22.json")))

    tok, model, stop = L.load()
    rows = []
    for t in traps:
        i, q = t["id"], t["question"]
        admitted = cleaned[str(i)]
        p_without = L.prompt_plain(tok, q)
        p_with = L.prompt_notebook(tok, admitted, q) if admitted else p_without
        ans = L.contrastive_generate(model, tok, p_with, p_without, stop, greedy=True)
        rows.append({"id": i, "question": q,
                     "gold_fact": nb[i]["authoritative_fact"], "n_admitted": len(admitted), "answer": ans})
        print(f"#{i:>2} admitted={len(admitted)}  {ans[:60]}", flush=True)

    json.dump({"case": "protected_gatekeeper22", "rows": rows},
              open(os.path.join(HERE, "protected22_answers.json"), "w"), ensure_ascii=False, indent=2)
    print("Saved protected22_answers.json")


if __name__ == "__main__":
    main()
