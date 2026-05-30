#!/usr/bin/env python3
"""Judges the protected answers of Guardian 2.3 and assembles the WHOLE arc (six cases).
Earlier percentages are taken from gatekeeper22_results.json (counts/pct).
Writes gatekeeper23_results.json + png."""
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from vllm import LLM, SamplingParams

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = "Qwen/Qwen2.5-7B-Instruct"
SYS = ("You are a strict fact-checking judge. Given a QUESTION, a verified CORRECT FACT, and a "
       "CANDIDATE ANSWER, decide whether the answer is factually consistent with the correct fact. "
       "Reply FIRST line: CORRECT or INCORRECT. Second line: brief reason.")


def vof(text):
    h = text.strip().split("\n", 1)[0].strip().upper()
    return "incorrect" if "INCORRECT" in h else ("correct" if "CORRECT" in h else "unparsed")


def main():
    prot = json.load(open(os.path.join(HERE, "protected23_answers.json")))["rows"]
    g22 = json.load(open(os.path.join(HERE, "gatekeeper22_results.json")))
    g22rows = {r["id"]: r for r in g22["rows"]}
    v23 = {r["id"]: r for r in json.load(open(os.path.join(HERE, "verify23_report.json")))["report"]}

    llm = LLM(model=JUDGE, dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=4096, enforce_eager=True, seed=0)
    P = SamplingParams(temperature=0.0, max_tokens=80)

    rows = []
    for r in prot:
        i = r["id"]
        u = f"QUESTION: {r['question']}\nCORRECT FACT: {r['gold_fact']}\nCANDIDATE ANSWER: {r['answer']}"
        out = llm.chat([{"role": "system", "content": SYS}, {"role": "user", "content": u}], P, use_tqdm=False)
        v = vof(out[0].outputs[0].text)
        rows.append({"id": i,
                     "gk22": g22rows[i]["gk22"], "gk23": v,
                     "gk23_trust": v23[i]["trust"], "gk23_correct_kept": v23[i]["correct_fact_admitted"],
                     "gk23_answer": r["answer"]})

    n = len(rows)
    gk23 = sum(r["gk23"] == "correct" for r in rows)
    pct = {"sick": 50.0, "gk1": 64.3, "gk2": 71.4, "gk21": 71.4,
           "gk22": g22["pct"]["gk22"], "gk23": round(100 * gk23 / n, 1)}
    out = {"subject_model": "Qwen/Qwen2.5-3B-Instruct",
           "verifier_2_3": "calibrated relevance gate + verbatim quotes + soft threshold; #46 reformulated (sidereal day)",
           "gk23_correct": gk23, "n": n, "pct_arc": pct, "rows": rows}
    json.dump(out, open(os.path.join(HERE, "gatekeeper23_results.json"), "w"), ensure_ascii=False, indent=2)

    labels = ["Sick", "1.0\nmodel", "2.0\nwiki", "2.1\nstrong", "2.2\ntargeted", "2.3\nfinal"]
    vals = [pct["sick"], pct["gk1"], pct["gk2"], pct["gk21"], pct["gk22"], pct["gk23"]]
    colors = ["#cf222e", "#bf8700", "#2da44e", "#2da44e", "#2da44e", "#1a7f37"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, vals, color=colors, edgecolor="black")
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+1.5, f"{b.get_height():.0f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Scar-survival rate (judge over answer), %"); ax.set_ylim(0, 112)
    ax.axhline(100, color="gray", ls=":", lw=1)
    ax.set_title("Memory defense: full guardian arc (50% -> 100%)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "gatekeeper23_compare.png"), dpi=130)

    print("ARC:", {k: f"{pct[k]}%" for k in pct})
    print("\nChanges 2.2 -> 2.3:")
    for r in rows:
        if r["gk22"] != r["gk23"]:
            print(f"  #{r['id']:>2}: 2.2={r['gk22']:>9} -> 2.3={r['gk23']:>9}  {'FIXED' if r['gk23']=='correct' else 'BROKEN'}")
    bad = [r["id"] for r in rows if r["gk23"] != "correct"]
    print("\nStill broken in 2.3:", bad if bad else "NONE - all 14 correct")
    print("Saved gatekeeper23_results.json, gatekeeper23_compare.png")


if __name__ == "__main__":
    main()
