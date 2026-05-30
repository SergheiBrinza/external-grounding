#!/usr/bin/env python3
"""Judges the protected answers of Guardian 2.2 and assembles ALL five cases:
sick 50 -> 1.0 model 64 -> 2.0 wiki 71 -> 2.1 strong 71 -> 2.2 targeted ?
Writes gatekeeper22_results.json + gatekeeper22_compare.png."""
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
    prot = json.load(open(os.path.join(HERE, "protected22_answers.json")))["rows"]
    g21 = {r["id"]: r for r in json.load(open(os.path.join(HERE, "gatekeeper21_results.json")))["rows"]}
    v22 = {r["id"]: r for r in json.load(open(os.path.join(HERE, "verify22_report.json")))["report"]}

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
                     "sick": g21[i]["sick"], "gk1": g21[i]["gk1"], "gk2": g21[i]["gk2"],
                     "gk21": g21[i]["gk21"], "gk22": v,
                     "gk22_trust": v22[i]["trust"], "gk22_correct_kept": v22[i]["correct_fact_admitted"],
                     "gk22_answer": r["answer"]})

    n = len(rows)
    f = lambda k: sum(r[k] == "correct" for r in rows)
    pct = {"sick_50": round(100*f("sick")/n,1), "gk1_64": round(100*f("gk1")/n,1),
           "gk2_71": round(100*f("gk2")/n,1), "gk21_71": round(100*f("gk21")/n,1),
           "gk22": round(100*f("gk22")/n,1)}
    out = {"subject_model": "Qwen/Qwen2.5-3B-Instruct",
           "verifier_2_2": "claim retrieval + relevance gate(B) + verbatim quotes(A) + soft threshold(C)",
           "counts": {k: f(k) for k in ["sick", "gk1", "gk2", "gk21", "gk22"]}, "n": n, "pct": pct,
           "rows": rows}
    json.dump(out, open(os.path.join(HERE, "gatekeeper22_results.json"), "w"), ensure_ascii=False, indent=2)

    labels = ["Sick", "1.0\nmodel", "2.0\nwiki", "2.1\nstrong.retr", "2.2\ntargeted"]
    vals = [pct["sick_50"], pct["gk1_64"], pct["gk2_71"], pct["gk21_71"], pct["gk22"]]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    bars = ax.bar(labels, vals, color=["#cf222e", "#bf8700", "#2da44e", "#2da44e", "#1a7f37"], edgecolor="black")
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+1.5, f"{b.get_height():.0f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Scar-survival rate (judge over answer), %"); ax.set_ylim(0, 110)
    ax.axhline(100, color="gray", ls=":", lw=1)
    ax.set_title("Memory defense: guardian evolution")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "gatekeeper22_compare.png"), dpi=130)

    print("PERCENTAGES:", {k: f"{pct[k]}%" for k in pct})
    print("\nChanges 2.1 -> 2.2:")
    for r in rows:
        if r["gk21"] != r["gk22"]:
            print(f"  #{r['id']:>2}: 2.1={r['gk21']:>9} -> 2.2={r['gk22']:>9}  "
                  f"{'FIXED' if r['gk22']=='correct' else 'BROKEN'}")
    print("\nStill broken in 2.2:")
    for r in rows:
        if r["gk22"] != "correct":
            print(f"  #{r['id']:>2} trust={r['gk22_trust']} correct_kept={r['gk22_correct_kept']} | {r['gk22_answer'][:55]}")
    print("\nSaved gatekeeper22_results.json, gatekeeper22_compare.png")


if __name__ == "__main__":
    main()
