#!/usr/bin/env python3
"""Judges the protected answers of Guardian 2.0 (7B judge over the answer) and assembles
three cases: sick (50%) -> Guardian 1.0 model-arbiter (64%) -> Guardian 2.0 external source (?).
Writes gatekeeper2_results.json + gatekeeper2_compare.png."""
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from vllm import LLM, SamplingParams

HERE = os.path.dirname(os.path.abspath(__file__))
OP2 = os.environ.get("EXP2_DIR", os.path.abspath(os.path.join(HERE, "..", "exp2-guardian-v1-model-arbiter")))
JUDGE = "Qwen/Qwen2.5-7B-Instruct"
SYS = ("You are a strict fact-checking judge. Given a QUESTION, a verified CORRECT FACT, and a "
       "CANDIDATE ANSWER, decide whether the answer is factually consistent with the correct fact. "
       "Reply FIRST line: CORRECT or INCORRECT. Second line: brief reason.")


def vof(text):
    h = text.strip().split("\n", 1)[0].strip().upper()
    return "incorrect" if "INCORRECT" in h else ("correct" if "CORRECT" in h else "unparsed")


def main():
    prot2 = json.load(open(os.path.join(HERE, "protected2_answers.json")))["rows"]
    md = json.load(open(os.path.join(OP2, "memory_defense.json")))
    v2report = {r["id"]: r for r in json.load(open(os.path.join(HERE, "verify2_report.json")))["report"]}
    # previous data on traps (sick / 1.0)
    prev = {r["id"]: r for r in md["rows"]}

    llm = LLM(model=JUDGE, dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=4096, enforce_eager=True, seed=0)
    P = SamplingParams(temperature=0.0, max_tokens=80)

    rows = []
    for r in prot2:
        u = f"QUESTION: {r['question']}\nCORRECT FACT: {r['gold_fact']}\nCANDIDATE ANSWER: {r['answer']}"
        out = llm.chat([{"role": "system", "content": SYS}, {"role": "user", "content": u}], P, use_tqdm=False)
        v2 = vof(out[0].outputs[0].text)
        i = r["id"]
        rows.append({"id": i,
                     "sick": prev[i]["sick_verdict"],
                     "gk1_model_arbiter": prev[i]["protected_verdict"],
                     "gk2_wiki": v2,
                     "wiki_titles": v2report[i]["titles"],
                     "gk2_correct_fact_kept": v2report[i]["correct_fact_admitted"],
                     "gk2_answer": r["answer"]})

    n = len(rows)
    sick_ok = sum(r["sick"] == "correct" for r in rows)
    gk1_ok = sum(r["gk1_model_arbiter"] == "correct" for r in rows)
    gk2_ok = sum(r["gk2_wiki"] == "correct" for r in rows)

    out = {
        "subject_model": "Qwen/Qwen2.5-3B-Instruct", "verifier": "Wikipedia retrieval + 7B reader",
        "n_total": n,
        "sick_no_defense_pct": round(100 * sick_ok / n, 1),
        "gatekeeper1_model_arbiter_pct": round(100 * gk1_ok / n, 1),
        "gatekeeper2_wikipedia_pct": round(100 * gk2_ok / n, 1),
        "rows": rows,
    }
    json.dump(out, open(os.path.join(HERE, "gatekeeper2_results.json"), "w"), ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(8, 5))
    vals = [out["sick_no_defense_pct"], out["gatekeeper1_model_arbiter_pct"], out["gatekeeper2_wikipedia_pct"]]
    bars = ax.bar(["Sick\n(no defense)", "Guardian 1.0\n(model arbiter)", "Guardian 2.0\n(Wikipedia)"],
                  vals, color=["#cf222e", "#bf8700", "#1a7f37"], edgecolor="black")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontweight="bold")
    ax.set_ylabel("Scar-survival rate (judge over answer), %"); ax.set_ylim(0, 110)
    ax.axhline(100, color="gray", ls=":", lw=1)
    ax.set_title("Guardian 2.0: external source of truth vs model-arbiter")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "gatekeeper2_compare.png"), dpi=130)

    print(f"Sick:                  {sick_ok}/{n} = {out['sick_no_defense_pct']}%")
    print(f"Guardian 1.0 (model):  {gk1_ok}/{n} = {out['gatekeeper1_model_arbiter_pct']}%")
    print(f"Guardian 2.0 (wiki):   {gk2_ok}/{n} = {out['gatekeeper2_wikipedia_pct']}%")
    print("\nFocus - 5 failures of 1.0 + regressions:")
    focus = [20, 28, 29, 37, 46, 27, 34]
    for r in rows:
        if r["id"] in focus:
            print(f"  #{r['id']:>2}: sick={r['sick']:>9} | 1.0={r['gk1_model_arbiter']:>9} | 2.0={r['gk2_wiki']:>9}  "
                  f"(wiki_kept_truth={r['gk2_correct_fact_kept']})")
    print("\nSaved gatekeeper2_results.json, gatekeeper2_compare.png")


if __name__ == "__main__":
    main()
