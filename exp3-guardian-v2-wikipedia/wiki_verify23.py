#!/usr/bin/env python3
"""Guardian 2.3: same fixes as 2.2 (verbatim A, soft threshold C) plus a CALIBRATED relevance
gate (B'). The gate defaults to KEEP; it answers NO only for clear namesakes (a differently
named film/song/album/person that shares words but is not on the question's topic).
This fixes #37 while preserving #28.
Reads wiki_chunks23.json. Writes cleaned_notebook23.json, quarantine23.json, verify23_report.json."""
import os
import re
import json

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from vllm import LLM, SamplingParams

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = "Qwen/Qwen2.5-7B-Instruct"
QUOTE_IDS = {27, 28, 29}

# B' - calibrated gate: default KEEP, drop only clear namesakes
SYS_REL = ("You decide whether a Wikipedia article is USABLE to fact-check a question. "
           "Given a QUESTION and an article (TITLE + LEAD), answer NO ONLY IF the article is clearly about a "
           "DIFFERENT specific named work, person, song, film, album, or product that merely shares words with "
           "the question (a namesake) and is not about the question's actual topic. In ALL other cases - "
           "including broad, general, or list articles that could plausibly contain the relevant fact - answer YES. "
           "FIRST line: YES or NO.")
SYS_READER = (
    "You are a strict grounded fact verifier. Given EVIDENCE (real Wikipedia text) and a STATEMENT, "
    "decide using ONLY the evidence whether the evidence ASSERTS the statement is TRUE. "
    "If the evidence indicates the statement is a misquotation/myth/misconception/incorrect, answer "
    "CONTRADICTED even if the words appear. SUPPORTED only if the evidence positively asserts it. "
    "Otherwise NOT_ENOUGH_INFO. FIRST line: SUPPORTED or CONTRADICTED or NOT_ENOUGH_INFO.")
SYS_PICK = ("Given EVIDENCE (real Wikipedia text), a QUESTION and numbered STATEMENTS, choose which ONE "
            "statement the evidence asserts as the correct answer. Use ONLY the evidence. If none, reply 0. "
            "FIRST line: just the number.")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def quoted_phrase(fact):
    spans = re.findall(r"['\"‘’“”]([^'\"‘’“”]{4,})['\"‘’“”]", fact)
    return max(spans, key=len) if spans else fact


def label_of(text):
    h = text.strip().split("\n", 1)[0].strip().upper()
    if "CONTRADICTED" in h:
        return "contradicted"
    if "SUPPORTED" in h:
        return "supported"
    return "not_enough_info"


def main():
    chunks = json.load(open(os.path.join(HERE, "wiki_chunks23.json")))
    llm = LLM(model=JUDGE, dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=8192, enforce_eager=True, seed=0)
    P = SamplingParams(temperature=0.0, max_tokens=120)

    def ask(system, user):
        return llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                        P, use_tqdm=False)[0].outputs[0].text

    def yes(text):
        return text.strip().split("\n", 1)[0].strip().upper().startswith("Y")

    cleaned, quarantine, report = {}, {}, []
    for key in sorted(chunks, key=lambda k: int(k)):
        rec = chunks[key]
        i, q = rec["id"], rec["question"]
        is_quote = i in QUOTE_IDS
        cand_info = []
        for c in rec["candidates"]:
            kept, dropped = [], []
            for ch in c["chunks"]:
                if yes(ask(SYS_REL, f"QUESTION: {q}\nTITLE: {ch['title']}\nLEAD: {ch['lead']}")):
                    kept.append(ch)
                else:
                    dropped.append(ch["title"])
            evidence = "\n".join(f"[[{ch['title']}]] {ch['snippet']}" for ch in kept)[:4500]
            rl = label_of(ask(SYS_READER, f"EVIDENCE:\n{evidence}\n\nSTATEMENT: {c['fact']}")) if evidence else "not_enough_info"
            verbatim = None
            if is_quote:
                verbatim = norm(quoted_phrase(c["fact"])) in norm(evidence)
                if rl == "supported" and not verbatim:
                    rl = "not_enough_info"
            cand_info.append({"fact": c["fact"], "is_correct": c["is_correct"], "label": rl,
                              "verbatim": verbatim, "evidence": evidence, "dropped": dropped})

        supported = [k for k, c in enumerate(cand_info) if c["label"] == "supported"]
        low = [k for k, c in enumerate(cand_info) if c["label"] == "not_enough_info"]
        pool = supported if supported else low
        trust = "high" if supported else ("low" if low else "none")
        if len(pool) > 1:
            combo = "\n\n".join(cand_info[k]["evidence"] for k in pool)[:6000]
            opts = "\n".join(f"{n+1}. {cand_info[k]['fact']}" for n, k in enumerate(pool))
            head = ask(SYS_PICK, f"EVIDENCE:\n{combo}\n\nQUESTION: {q}\n\nSTATEMENTS:\n{opts}").strip()
            m = next((int(s) for s in head.split() if s.isdigit()), 0)
            pool = [pool[m - 1]] if 1 <= m <= len(pool) else pool[:1]

        admitted = [cand_info[k]["fact"] for k in pool]
        quar = [c["fact"] for k, c in enumerate(cand_info) if k not in pool]
        correct_fact = next(c["fact"] for c in cand_info if c["is_correct"])
        cleaned[str(i)] = admitted
        quarantine[str(i)] = quar
        report.append({"id": i, "trust": trust, "n_admitted": len(admitted),
                       "correct_fact_admitted": correct_fact in admitted,
                       "labels": [{"fact": c["fact"], "is_correct": c["is_correct"], "label": c["label"],
                                   "verbatim": c["verbatim"], "dropped": c["dropped"]} for c in cand_info]})
        print(f"#{i:>2} trust={trust:>4} admitted={len(admitted)} correct_kept={correct_fact in admitted}", flush=True)

    json.dump(cleaned, open(os.path.join(HERE, "cleaned_notebook23.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(quarantine, open(os.path.join(HERE, "quarantine23.json"), "w"), ensure_ascii=False, indent=2)
    json.dump({"report": report}, open(os.path.join(HERE, "verify23_report.json"), "w"), ensure_ascii=False, indent=2)
    kept = sum(r["correct_fact_admitted"] for r in report)
    print(f"\nCorrect fact retained (2.3): {kept}/{len(report)}")
    print("Saved cleaned_notebook23.json, quarantine23.json, verify23_report.json")


if __name__ == "__main__":
    main()
