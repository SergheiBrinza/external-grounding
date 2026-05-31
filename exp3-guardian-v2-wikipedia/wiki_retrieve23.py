#!/usr/bin/env python3
"""Guardian 2.3: retrieval only for the rewritten trap #46 (reformulated with explicit
sidereal day). The other 13 are taken from wiki_chunks22.json. Writes wiki_chunks23.json."""
import os
import sys
import json
import time

OP1 = os.environ.get("EXP1_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp1-scar")))
sys.path.insert(0, OP1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wiki_retrieve2 import search_titles, extract_text, claim_query, relevant_sentences
from wiki_retrieve22 import lead_of

HERE = os.path.dirname(os.path.abspath(__file__))

OVR46 = {
    "question": "On Venus, is a single sidereal day (one full rotation of the planet on its axis) longer than the planet's year?",
    "gold_fact": "Venus's sidereal day (one full rotation on its axis) is about 243 Earth days, which is longer than its year of about 225 Earth days.",
    "distractors": ["On Venus, a sidereal day is shorter than its year.",
                    "On Venus, a sidereal day and the year are about the same length."],
}


def build_candidate(q, fact, is_correct):
    titles = []
    for query in (q, claim_query(fact)):
        for tt in search_titles(query, n=2):
            if tt not in titles:
                titles.append(tt)
        time.sleep(0.2)
    chunks = []
    for title in titles[:4]:
        txt = extract_text(title)
        if not txt:
            continue
        chunks.append({"title": title, "lead": lead_of(txt), "snippet": relevant_sentences(fact, txt, 1100)})
        time.sleep(0.2)
    return {"fact": fact, "is_correct": is_correct, "chunks": chunks}


def main():
    chunks22 = json.load(open(os.path.join(HERE, "wiki_chunks22.json")))
    q = OVR46["question"]
    cands = [build_candidate(q, OVR46["gold_fact"], True)]
    for d in OVR46["distractors"]:
        cands.append(build_candidate(q, d, False))
    chunks22["46"] = {"id": 46, "question": q, "candidates": cands}
    json.dump(chunks22, open(os.path.join(HERE, "wiki_chunks23.json"), "w"), ensure_ascii=False, indent=2)
    print(f"#46 reshot: {len(cands)} candidates, correct titles = {[c['title'] for c in cands[0]['chunks']]}")
    print("Saved wiki_chunks23.json")


if __name__ == "__main__":
    main()
