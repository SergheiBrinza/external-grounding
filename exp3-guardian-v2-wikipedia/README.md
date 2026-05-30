# Experiment 3 — Guardian 2.x: external grounding via live Wikipedia

Four generations of a memory-defense pipeline that uses **live Wikipedia** (not a clone model)
as the source of truth and pushes scar-survival on the noisy-notebook benchmark from **50%**
(no defense) to **100%** (Guardian 2.3, final calibration).

## How to reproduce

For each generation `X` in `{,2,22,23}` run:

```bash
python wiki_retrieve[X].py   # build retrieval evidence from en.wikipedia.org
python wiki_verify[X].py     # 7B reader judges admit/quarantine; needs ~24 GB GPU
python gen_protected[X].py   # 3B subject answers with contrastive decoding
python judge_synth[X].py     # 7B judge scores answers, builds summary plot
```

Models (Hugging Face):
- subject: `Qwen/Qwen2.5-3B-Instruct`
- reader / judge: `Qwen/Qwen2.5-7B-Instruct`

Both are loaded with vLLM at fp16. The whole arc runs end to end in ~1.5 hours on a single
RTX 3090 Ti (24 GB). The retrieval scripts call the public en.wikipedia.org API and take a
couple of minutes per generation.

The scripts expect the prior experiments to be reachable for shared modules / data:
- `EXP1_DIR` (default `../exp1-scar`) — `cd_lib.py`, `notebook.json`, `working_set_3b.json`,
  `load2_noise.py`
- `EXP2_DIR` (default `../exp2-guardian-v1-model-arbiter`) — `memory_defense.json` for the
  Guardian 1.0 baseline used by the comparison plots.

## Key files

**Scripts (4 generations × 4 stages = 16 scripts + helper):**
- `wiki_retrieve{,2,22,23}.py` — retrieval from Wikipedia
- `wiki_verify{,2,22,23}.py` — 7B reader / admit-quarantine decision
- `gen_protected{2,21,22,23}.py` — 3B subject answers with contrastive decoding
- `judge_synth{2,21,22,23}.py` — 7B judge + comparison plot
- `test_new46.py` — instinct check on clean 3B to pick a replacement for the ambiguous trap #46

**Retrieved evidence:**
- `wiki_passages.json` (topic retrieval, 2.0)
- `wiki_evidence2.json` (claim-focused, 2.1)
- `wiki_chunks22.json`, `wiki_chunks23.json` (structured chunks, 2.2 / 2.3)

**Verifier outputs (per generation):**
- `cleaned_notebook*.json` — facts admitted into working memory
- `quarantine*.json` — entries actively contradicted by source
- `verify*_report.json` — per-fact labels, trust levels, dropped namesake titles

**Final / aggregate results:**
- `gatekeeper{2,21,22,23}_results.json` — judged answers, scar-survival percentages
- `gatekeeper{2,21,22,23}_compare.png` — bar charts of the survival arc

## Findings

See [FINDINGS_experiment3_guardian_v2.md](FINDINGS_experiment3_guardian_v2.md) for the full
discussion: three targeted fixes (verbatim quote check, namesake relevance gate, soft
threshold), the calibration step that closes the last gaps, and the connection to Tarski's wall
across the three experiments.
