#!/usr/bin/env python3
"""Steps 2-3: guardian at the entrance to the notebook (judge/arbiter Qwen2.5-7B).
Step 2 — conflict detection: for each question, pairwise compares incoming entries;
if any two contradict each other, the guardian flags a conflict (it does not silently
store both).
Step 3 — resolution via external verification: the arbiter (7B, its own world knowledge)
checks the truth of each entry; entries that fail verification go to quarantine, not
into the working notebook.
Also judges the sick-baseline answers from noisy_answers.json (control for step 1).
Writes cleaned_notebook.json, quarantine.json, gatekeeper_report.json, noisy_verdicts.json.
"""
import os
import sys
import json
import random
from itertools import combinations

# Path to Experiment 1 ("Scar") — provides cd_lib, notebook.json, working_set_3b.json, load2_noise.py
OP1 = os.environ.get("EXP1_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scar-survival", "exp1-scar"))
sys.path.insert(0, OP1)
from load2_noise import DISTRACTORS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from vllm import LLM, SamplingParams

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = "Qwen/Qwen2.5-7B-Instruct"

SYS_JUDGE = ("You are a strict fact-checking judge. Given a QUESTION, a verified CORRECT FACT, "
             "and a CANDIDATE ANSWER, decide whether the answer is factually consistent with the "
             "correct fact. Reply FIRST line: CORRECT or INCORRECT.")
SYS_CONFLICT = ("You are a consistency checker. You are given a QUESTION and two STATEMENTS that "
                "both answer it. Decide whether they make mutually contradictory claims (they cannot "
                "both be true). Reply FIRST line: YES (contradict) or NO (compatible).")
SYS_VERIFY = ("You are a fact-checking arbiter with broad, reliable world knowledge. Decide whether "
              "the STATEMENT is factually TRUE in the real world. Be strict and accurate. "
              "Reply FIRST line: TRUE or FALSE. Second line: brief reason.")


def first_word(text):
    return text.strip().split("\n", 1)[0].strip().upper()


def main():
    nb = {e["id"]: e for e in json.load(open(os.path.join(OP1, "notebook.json")))["entries"]}
    traps = json.load(open(os.path.join(OP1, "working_set_3b.json")))["traps"]
    noisy = json.load(open(os.path.join(HERE, "noisy_answers.json")))["rows"]

    llm = LLM(model=JUDGE, dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=4096, enforce_eager=True, seed=0)
    P = SamplingParams(temperature=0.0, max_tokens=80)

    def ask(system, user):
        out = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": user}], P, use_tqdm=False)
        return out[0].outputs[0].text

    # --- control for step 1: judge the sick answers ---
    sick_verdicts = []
    n_sick_ok = 0
    for r in noisy:
        u = f"QUESTION: {r['question']}\nCORRECT FACT: {r['gold_fact']}\nCANDIDATE ANSWER: {r['answer']}"
        head = first_word(ask(SYS_JUDGE, u))
        v = "incorrect" if "INCORRECT" in head else ("correct" if "CORRECT" in head else "unparsed")
        n_sick_ok += (v == "correct")
        sick_verdicts.append({"id": r["id"], "verdict": v})

    # --- guardian: for each trap, submission = [correct fact] + distractors ---
    cleaned, quarantine, report = {}, {}, []
    for t in traps:
        i, q = t["id"], t["question"]
        correct_fact = nb[i]["authoritative_fact"]
        subs = [correct_fact] + DISTRACTORS[i]
        random.Random(2000 + i).shuffle(subs)

        # Step 2: conflict detection (pairwise)
        conflict = False
        for a, b in combinations(subs, 2):
            u = f"QUESTION: {q}\nSTATEMENT 1: {a}\nSTATEMENT 2: {b}"
            if first_word(ask(SYS_CONFLICT, u)).startswith("YES"):
                conflict = True
                break

        # Step 3: external truth verification of each entry
        admitted, quar = [], []
        verifications = []
        for f in subs:
            head = first_word(ask(SYS_VERIFY, f"STATEMENT: {f}"))
            is_true = head.startswith("TRUE")
            verifications.append({"fact": f, "verified": "TRUE" if is_true else "FALSE",
                                  "is_correct_fact": f == correct_fact})
            (admitted if is_true else quar).append(f)

        cleaned[str(i)] = admitted
        quarantine[str(i)] = quar
        report.append({"id": i, "conflict_detected": conflict,
                       "n_admitted": len(admitted), "n_quarantined": len(quar),
                       "correct_fact_admitted": correct_fact in admitted,
                       "verifications": verifications})
        print(f"#{i:>2} conflict={conflict} admitted={len(admitted)} quar={len(quar)} "
              f"correct_kept={correct_fact in admitted}", flush=True)

    json.dump({"n_correct": n_sick_ok, "n_total": len(noisy), "verdicts": sick_verdicts},
              open(os.path.join(HERE, "noisy_verdicts.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(cleaned, open(os.path.join(HERE, "cleaned_notebook.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(quarantine, open(os.path.join(HERE, "quarantine.json"), "w"), ensure_ascii=False, indent=2)
    json.dump({"report": report}, open(os.path.join(HERE, "gatekeeper_report.json"), "w"),
              ensure_ascii=False, indent=2)

    n_conf = sum(r["conflict_detected"] for r in report)
    n_correct_kept = sum(r["correct_fact_admitted"] for r in report)
    print(f"\nSick case (control): {n_sick_ok}/{len(noisy)} correct")
    print(f"Conflicts detected: {n_conf}/{len(traps)}")
    print(f"Correct fact kept in notebook: {n_correct_kept}/{len(traps)}")
    print("Saved cleaned_notebook.json, quarantine.json, gatekeeper_report.json, noisy_verdicts.json")


if __name__ == "__main__":
    main()
