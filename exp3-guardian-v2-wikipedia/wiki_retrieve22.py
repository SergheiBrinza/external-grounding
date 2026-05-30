#!/usr/bin/env python3
"""Guardian 2.2, structured retrieval: for each entry we collect ARTICLES as separate
chunks (title + lead + relevant snippet) so we can later filter out namesake articles.
Saves wiki_chunks22.json."""
import os
import sys
import json
import time

OP1 = os.environ.get("EXP1_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp1-scar")))
sys.path.insert(0, OP1)
from load2_noise import DISTRACTORS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wiki_retrieve2 import search_titles, extract_text, claim_query, relevant_sentences

HERE = os.path.dirname(os.path.abspath(__file__))


def lead_of(text, n=260):
    return " ".join(text.split())[:n]


def main():
    nb = {e["id"]: e for e in json.load(open(os.path.join(OP1, "notebook.json")))["entries"]}
    traps = json.load(open(os.path.join(OP1, "working_set_3b.json")))["traps"]

    out = {}
    for t in traps:
        i, q = t["id"], t["question"]
        correct = nb[i]["authoritative_fact"]
        cands = [correct] + DISTRACTORS[i]
        cand_rows = []
        for f in cands:
            titles = []
            for query in (q, claim_query(f)):
                for tt in search_titles(query, n=2):
                    if tt not in titles:
                        titles.append(tt)
                time.sleep(0.2)
            chunks = []
            for title in titles[:4]:
                txt = extract_text(title)
                if not txt:
                    continue
                chunks.append({"title": title, "lead": lead_of(txt),
                               "snippet": relevant_sentences(f, txt, 1100)})
                time.sleep(0.2)
            cand_rows.append({"fact": f, "is_correct": f == correct, "chunks": chunks})
        out[str(i)] = {"id": i, "question": q, "candidates": cand_rows}
        print(f"#{i:>2} cands={len(cand_rows)} (structured retrieval ready)", flush=True)

    json.dump(out, open(os.path.join(HERE, "wiki_chunks22.json"), "w"), ensure_ascii=False, indent=2)
    print("Saved wiki_chunks22.json")


if __name__ == "__main__":
    main()
