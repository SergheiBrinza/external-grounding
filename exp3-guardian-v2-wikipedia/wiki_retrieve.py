#!/usr/bin/env python3
"""Guardian 2.0, retrieval step: pull REAL text from live Wikipedia for each trap.
The search query is built from the TOPIC of the question (without hinting the correct answer).
Saves wiki_passages.json. Network: en.wikipedia.org (search API + extracts API)."""
import os
import re
import json
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
UA = "second-loop-research/2.0 (https://github.com/SergheiBrinza/external-grounding)"
API = "https://en.wikipedia.org/w/api.php"

# Topic queries (by question topic, not by the answer)
QUERIES = {
    13: "goldfish memory span how long",
    16: "tongue map taste sweet regions",
    20: "tallest mountain measured from base to summit",
    23: "first European to reach the Americas Norse",
    27: "Darth Vader I am your father line Empire Strikes Back",
    28: "Snow White Evil Queen magic mirror on the wall line",
    29: "Play it again Sam Casablanca misquotation",
    34: "first circumnavigation of the Earth completed expedition",
    35: "first to propose heliocentrism Earth revolves around the Sun",
    36: "first woman in space",
    37: "first animals in space fruit flies",
    38: "history who invented the telescope",
    40: "oldest surviving feature-length animated film",
    46: "Venus rotation length of day compared to year",
}


def _get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


def search_titles(query, n=3):
    d = _get({"action": "query", "list": "search", "srsearch": query,
              "format": "json", "srlimit": n})
    return [h["title"] for h in d["query"]["search"]]


def extract_text(title):
    d = _get({"action": "query", "prop": "extracts", "explaintext": "1",
              "titles": title, "format": "json", "redirects": "1"})
    pages = d["query"]["pages"]
    page = next(iter(pages.values()))
    return page.get("extract", "")


STOP = set("what which who when how is are the a an of in on to from for and or "
           "does do did was were be been being measured first ever about into "
           "by with as at it its line say says exact part compared than".split())


def relevant_passage(question, full_text, max_chars=2200):
    """Take the article intro + the paragraphs closest to the QUESTION words."""
    paras = [p.strip() for p in re.split(r"\n+", full_text) if len(p.strip()) > 40]
    if not paras:
        return full_text[:max_chars]
    qwords = {w for w in re.findall(r"[a-z]+", question.lower()) if w not in STOP and len(w) > 3}
    intro = paras[0]
    scored = []
    for p in paras[1:]:
        pw = set(re.findall(r"[a-z]+", p.lower()))
        scored.append((len(qwords & pw), p))
    scored.sort(key=lambda x: -x[0])
    chosen = [intro]
    total = len(intro)
    for score, p in scored:
        if score == 0:
            break
        if total + len(p) > max_chars:
            p = p[: max(0, max_chars - total)]
        chosen.append(p)
        total += len(p)
        if total >= max_chars:
            break
    return "\n".join(chosen)[:max_chars]


def main():
    op1 = os.environ.get("EXP1_DIR", "../exp1-scar")
    traps = json.load(open(os.path.join(op1, "working_set_3b.json")))["traps"]
    out = {}
    for t in traps:
        i, q = t["id"], t["question"]
        titles = search_titles(QUERIES[i], n=3)
        passage_parts = []
        used = []
        for title in titles:
            txt = extract_text(title)
            if not txt:
                continue
            passage_parts.append(f"[[{title}]]\n" + relevant_passage(q, txt))
            used.append(title)
            time.sleep(0.3)
        passage = "\n\n".join(passage_parts)[:5000]
        out[str(i)] = {"id": i, "question": q, "query": QUERIES[i],
                       "titles": used, "passage": passage}
        print(f"#{i:>2} titles={used} | passage {len(passage)} chars", flush=True)
        time.sleep(0.3)

    json.dump(out, open(os.path.join(HERE, "wiki_passages.json"), "w"), ensure_ascii=False, indent=2)
    print("Saved wiki_passages.json")


if __name__ == "__main__":
    main()
