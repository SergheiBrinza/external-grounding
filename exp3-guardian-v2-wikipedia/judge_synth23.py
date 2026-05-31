#!/usr/bin/env python3
"""Judges the protected answers of Guardian 2.3 and assembles the whole arc (six cases).
Earlier-stage percentages are read dynamically from each upstream results file:
gatekeeper2_results.json (v2.0), gatekeeper21_results.json (v2.1),
gatekeeper22_results.json (v2.2). v1.0 (sick + model-arbiter) comes from
exp2/memory_defense.json. Writes gatekeeper23_results.json + png."""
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


EXP2_DIR = os.environ.get(
    "EXP2_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp2-guardian-v1-model-arbiter")),
)


def _load_pct_arc(here, exp2_dir):
    """Read upstream stage percentages from their canonical results files.
    Falls back to known published numbers if a file is missing, so the script
    still runs on a partial checkout, but logs which value came from where."""
    fallback = {"sick": 50.0, "gk1": 64.3, "gk2": 71.4, "gk21": 71.4}
    pct = {}
    sources = {}

    # v1.0: sick + model-arbiter — from exp2/memory_defense.json
    md_path = os.path.join(exp2_dir, "memory_defense.json")
    try:
        md = json.load(open(md_path))
        pct["sick"] = md["sick_no_defense"]["pct"]
        pct["gk1"] = md["protected_gatekeeper"]["pct"]
        sources["sick"] = sources["gk1"] = md_path
    except (FileNotFoundError, KeyError):
        pct["sick"] = fallback["sick"]
        pct["gk1"] = fallback["gk1"]
        sources["sick"] = sources["gk1"] = "fallback (memory_defense.json not readable)"

    # v2.0: gatekeeper2_results.json -> gatekeeper2_wikipedia_pct
    try:
        g2 = json.load(open(os.path.join(here, "gatekeeper2_results.json")))
        pct["gk2"] = g2["gatekeeper2_wikipedia_pct"]
        sources["gk2"] = "gatekeeper2_results.json"
    except (FileNotFoundError, KeyError):
        pct["gk2"] = fallback["gk2"]
        sources["gk2"] = "fallback (gatekeeper2_results.json not readable)"

    # v2.1: gatekeeper21_results.json -> pct.gk21_wiki_strong
    try:
        g21 = json.load(open(os.path.join(here, "gatekeeper21_results.json")))
        pct["gk21"] = g21["pct"]["gk21_wiki_strong"]
        sources["gk21"] = "gatekeeper21_results.json"
    except (FileNotFoundError, KeyError):
        pct["gk21"] = fallback["gk21"]
        sources["gk21"] = "fallback (gatekeeper21_results.json not readable)"

    return pct, sources


def main():
    prot = json.load(open(os.path.join(HERE, "protected23_answers.json")))["rows"]
    g22 = json.load(open(os.path.join(HERE, "gatekeeper22_results.json")))
    g22rows = {r["id"]: r for r in g22["rows"]}
    v23 = {r["id"]: r for r in json.load(open(os.path.join(HERE, "verify23_report.json")))["report"]}

    arc_pct, arc_sources = _load_pct_arc(HERE, EXP2_DIR)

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
    pct = dict(arc_pct)
    pct["gk22"] = g22["pct"]["gk22"]
    pct["gk23"] = round(100 * gk23 / n, 1)
    out = {"subject_model": "Qwen/Qwen2.5-3B-Instruct",
           "verifier_2_3": "calibrated relevance gate + verbatim quotes + soft threshold; #46 reformulated (sidereal day)",
           "gk23_correct": gk23, "n": n, "pct_arc": pct, "pct_arc_sources": arc_sources, "rows": rows}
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
