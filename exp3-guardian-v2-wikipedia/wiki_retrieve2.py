#!/usr/bin/env python3
"""Guardian 2.1, strengthened retrieval: CLAIM-focused. For EACH entry (truth/distractor)
we look for evidence by terms of the entry itself + a shared topic fragment.
Saves wiki_evidence2.json. Source: live en.wikipedia.org."""
import os
import re
import json
import time
import urllib.parse
import urllib.request

OP1 = os.environ.get("EXP1_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp1-scar")))
import sys
sys.path.insert(0, OP1)
from load2_noise import DISTRACTORS

HERE = os.path.dirname(os.path.abspath(__file__))
UA = "second-loop-research/2.1 (https://github.com/SergheiBrinza/external-grounding)"
API = "https://en.wikipedia.org/w/api.php"
STOP = set("what which who when how is are the a an of in on to from for and or does do did was "
           "were be been being measured first ever about into by with as at it its line say says "
           "exact part compared than this that not no yes only just actual real true false".split())


def _get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def search_titles(query, n=2):
    try:
        d = _get({"action": "query", "list": "search", "srsearch": query,
                  "format": "json", "srlimit": n})
        return [h["title"] for h in d["query"]["search"]]
    except Exception:
        return []


def extract_text(title):
    try:
        d = _get({"action": "query", "prop": "extracts", "explaintext": "1",
                  "titles": title, "format": "json", "redirects": "1"})
        page = next(iter(d["query"]["pages"].values()))
        return page.get("extract", "")
    except Exception:
        return ""


def claim_query(stmt):
    words = re.findall(r"[A-Za-z][A-Za-z'\-]+", stmt)
    keep = [w for w in words if (w[0].isupper() or len(w) > 4) and w.lower() not in STOP]
    return " ".join(keep[:8]) or stmt


def relevant_sentences(stmt, text, budget=1500):
    sents = re.split(r"(?<=[.!?])\s+", text)
    cw = {w.lower() for w in re.findall(r"[A-Za-z]+", stmt) if len(w) > 3 and w.lower() not in STOP}
    scored = sorted(((len(cw & set(re.findall(r"[a-z]+", s.lower()))), s) for s in sents),
                    key=lambda x: -x[0])
    out, tot = [], 0
    for sc, s in scored:
        if sc == 0:
            break
        out.append(s)
        tot += len(s)
        if tot >= budget:
            break
    return " ".join(out)[:budget]


def main():
    nb = {e["id"]: e for e in json.load(open(os.path.join(OP1, "notebook.json")))["entries"]}
    traps = json.load(open(os.path.join(OP1, "working_set_3b.json")))["traps"]
    topic = json.load(open(os.path.join(HERE, "wiki_passages.json")))  # topic passages from 2.0

    out = {}
    for t in traps:
        i, q = t["id"], t["question"]
        correct = nb[i]["authoritative_fact"]
        cands = [correct] + DISTRACTORS[i]
        topic_passage = topic[str(i)]["passage"][:1400]
        cand_rows = []
        for f in cands:
            titles = search_titles(claim_query(f), n=2)
            claim_ev = ""
            for title in titles:
                txt = extract_text(title)
                if txt:
                    claim_ev += f"[[{title}]] " + relevant_sentences(f, txt) + "\n"
                time.sleep(0.25)
            evidence = ("TOPIC EVIDENCE:\n" + topic_passage +
                        "\n\nCLAIM-FOCUSED EVIDENCE:\n" + claim_ev)[:4200]
            cand_rows.append({"fact": f, "is_correct": f == correct,
                              "claim_titles": titles, "evidence": evidence})
            time.sleep(0.2)
        out[str(i)] = {"id": i, "question": q, "candidates": cand_rows}
        print(f"#{i:>2} candidates={len(cand_rows)} (claim-focused retrieval ready)", flush=True)

    json.dump(out, open(os.path.join(HERE, "wiki_evidence2.json"), "w"), ensure_ascii=False, indent=2)
    print("Saved wiki_evidence2.json")


if __name__ == "__main__":
    main()
