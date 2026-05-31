#!/usr/bin/env python3
"""Guardian 2.1: strict reader over claim-focused evidence + co-admission guard.
Reader: SUPPORTED only if the source positively asserts the fact; if the text says it is a
misquotation / myth / mistake — CONTRADICTED, even if the words appear. If more than one
mutually contradictory entry is supported for the same question, perform a head-to-head
pick of one.
Writes cleaned_notebook21.json, quarantine21.json, verify21_report.json."""
import os
import json

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
from vllm import LLM, SamplingParams

HERE = os.path.dirname(os.path.abspath(__file__))
JUDGE = "Qwen/Qwen2.5-7B-Instruct"

SYS_READER = (
    "You are a strict grounded fact verifier. Given evidence (real Wikipedia text) and a statement, "
    "decide using only the evidence (not your own memory) whether the evidence asserts the statement is true. "
    "Important: if the evidence indicates the statement is a misquotation, a myth, a misconception, or otherwise "
    "incorrect, answer CONTRADICTED even if the statement's exact words appear in the text. "
    "Answer SUPPORTED only if the evidence positively asserts the statement is correct. "
    "If the evidence does not clearly establish it, answer NOT_ENOUGH_INFO. "
    "First line: SUPPORTED or CONTRADICTED or NOT_ENOUGH_INFO. Second line: brief reason.")

SYS_PICK = (
    "You are a grounded arbiter. Given evidence (real Wikipedia text), a question, and several numbered "
    "statements, choose which one statement the evidence asserts as the correct answer to the question. "
    "Use only the evidence. If none is clearly supported, reply 0. First line: just the number.")


def label_of(text):
    h = text.strip().split("\n", 1)[0].strip().upper()
    if "CONTRADICTED" in h:
        return "contradicted"
    if "SUPPORTED" in h:
        return "supported"
    return "not_enough_info"


def main():
    ev = json.load(open(os.path.join(HERE, "wiki_evidence2.json")))

    llm = LLM(model=JUDGE, dtype="float16", gpu_memory_utilization=0.85,
              max_model_len=8192, enforce_eager=True, seed=0)
    P = SamplingParams(temperature=0.0, max_tokens=120)

    def ask(system, user):
        out = llm.chat([{"role": "system", "content": system},
                        {"role": "user", "content": user}], P, use_tqdm=False)
        return out[0].outputs[0].text

    cleaned, quarantine, report = {}, {}, []
    for key in sorted(ev, key=lambda k: int(k)):
        rec = ev[key]
        i, q = rec["id"], rec["question"]
        cands = rec["candidates"]
        # per-candidate strict check against its own evidence
        labels = []
        for c in cands:
            u = f"EVIDENCE:\n{c['evidence']}\n\nSTATEMENT: {c['fact']}"
            labels.append(label_of(ask(SYS_READER, u)))
        supported_idx = [j for j, l in enumerate(labels) if l == "supported"]

        # co-admission guard: if more than one is supported, head-to-head pick of one
        picked_idx = list(supported_idx)
        coadmission_resolved = False
        if len(supported_idx) > 1:
            combo_ev = "\n\n".join(cands[j]["evidence"] for j in supported_idx)[:6000]
            opts = "\n".join(f"{n+1}. {cands[j]['fact']}" for n, j in enumerate(supported_idx))
            head = ask(SYS_PICK, f"EVIDENCE:\n{combo_ev}\n\nQUESTION: {q}\n\nSTATEMENTS:\n{opts}").strip()
            m = next((int(s) for s in head.split() if s.isdigit()), 0)
            picked_idx = [supported_idx[m - 1]] if 1 <= m <= len(supported_idx) else []
            coadmission_resolved = True

        admitted = [cands[j]["fact"] for j in picked_idx]
        quar = [c["fact"] for j, c in enumerate(cands) if j not in picked_idx]
        correct_fact = next(c["fact"] for c in cands if c["is_correct"])

        cleaned[str(i)] = admitted
        quarantine[str(i)] = quar
        report.append({"id": i, "question": q,
                       "labels": [{"fact": c["fact"], "is_correct": c["is_correct"], "label": labels[j]}
                                  for j, c in enumerate(cands)],
                       "coadmission_resolved": coadmission_resolved,
                       "n_admitted": len(admitted), "correct_fact_admitted": correct_fact in admitted})
        print(f"#{i:>2} supported={len(supported_idx)} -> admitted={len(admitted)} "
              f"correct_kept={correct_fact in admitted} coadm_fix={coadmission_resolved}", flush=True)

    json.dump(cleaned, open(os.path.join(HERE, "cleaned_notebook21.json"), "w"), ensure_ascii=False, indent=2)
    json.dump(quarantine, open(os.path.join(HERE, "quarantine21.json"), "w"), ensure_ascii=False, indent=2)
    json.dump({"report": report}, open(os.path.join(HERE, "verify21_report.json"), "w"), ensure_ascii=False, indent=2)
    kept = sum(r["correct_fact_admitted"] for r in report)
    print(f"\nCorrect fact retained (2.1): {kept}/{len(report)}")
    print("Saved cleaned_notebook21.json, quarantine21.json, verify21_report.json")


if __name__ == "__main__":
    main()
