# Experiment 2 — Guardian v1.0 (clone-arbiter)

A guardian (conflict detector + LLM arbiter + quarantine) placed at the
entrance to the external memory of Experiment 1's contrastive-decoding setup.
Tests whether a second LLM of the same family can keep lies out of the notebook
and so raise the scar-survival rate above the 50% noise floor seen in
Experiment 1.

**Headline result:** survival rises from 50% (no defense) to 64% with the
guardian. The guardian's mechanics (conflict detection 14/14) are flawless, but
the protected survival is bounded above by the arbiter's own accuracy — the 7B
clone shares the 3B subject's blind spots on the same 5 sticky facts, so the
defense ceiling is also 64%.

See `FINDINGS_experiment2_guardian.md` for the full discussion.

## How to reproduce

**Models needed** (from Hugging Face):
- `Qwen/Qwen2.5-3B-Instruct` — subject model (contrastive generation)
- `Qwen/Qwen2.5-7B-Instruct` — arbiter / judge

**Dependencies:** `vllm`, `transformers`, `torch`, `matplotlib`. Tested on a
single 24 GB GPU (e.g. RTX 3090 / 4090).

**Experiment 1 ("Scar") is required.** This experiment reuses
`cd_lib.py`, `notebook.json`, `working_set_3b.json`, and `load2_noise.py` from
that folder. Set the path with:

```bash
export EXP1_DIR=/path/to/experiment1_scar
```

**Run order:**

```bash
python gen_noisy.py        # ~5 min  — generates noisy_answers.json (3B)
python gatekeeper.py       # ~15 min — runs the guardian (7B) + judges sick
python gen_protected.py    # ~5 min  — generates protected_answers.json (3B)
python judge_and_synth.py  # ~10 min — judges protected, writes memory_defense.*
```

Total wall-clock: roughly 30-45 minutes on a single 24 GB GPU.

## Key files

**Scripts**
- `gen_noisy.py` — sick baseline: contrastive decoding over the noisy notebook
- `gatekeeper.py` — guardian: pairwise conflict detection + per-entry truth
  verification by the 7B arbiter; also judges the sick answers
- `gen_protected.py` — protected case: contrastive decoding over the cleaned
  notebook
- `judge_and_synth.py` — final judge over protected answers + summary + plot

**Data / intermediate**
- `noisy_answers.json` — 14 sick-case answers
- `cleaned_notebook.json` — entries that passed the guardian
- `quarantine.json` — entries the arbiter rejected

**Results**
- `noisy_verdicts.json` — judge verdicts on the sick case (7/14)
- `gatekeeper_report.json` — per-trap report (conflicts, admissions, rejections)
- `memory_defense.json` — final sick vs protected comparison
- `memory_defense.png` — bar chart: sick (50%) vs protected (64%) vs ceiling
  (64%)

**Findings**
- `FINDINGS_experiment2_guardian.md` — full write-up: setup, results, the
  arbiter-shares-blind-spots conclusion, and the path to Guardian 2.0.
