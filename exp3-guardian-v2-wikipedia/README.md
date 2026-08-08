# Experiment 3 — Guardian 2.x: external grounding via live Wikipedia

Four generations of a memory-defense pipeline that uses **live Wikipedia** (not a clone model)
as the source of truth and pushes scar-survival on the noisy-notebook benchmark from **50%**
(no defense) to **92.9%** (13/14, Guardian 2.3), and to **100%** once one genuinely ambiguous
trap (#46) is reformulated.

## How to reproduce

The file-naming suffix differs between the retrieval/verify scripts and the
gen/judge scripts: `wiki_*.py` uses suffix `{,2,22,23}` for v2.0/2.1/2.2/2.3,
while `gen_protected*.py` and `judge_synth*.py` use `{2,21,22,23}` for the same
four generations. The mapping is:

| Generation | Retrieval                | Verifier            | Protected answers   | Judge + plot       |
|------------|--------------------------|---------------------|---------------------|--------------------|
| v2.0       | `wiki_retrieve.py`       | `wiki_verify.py`    | `gen_protected2.py` | `judge_synth2.py`  |
| v2.1       | `wiki_retrieve2.py`      | `wiki_verify2.py`   | `gen_protected21.py`| `judge_synth21.py` |
| v2.2       | `wiki_retrieve22.py`     | `wiki_verify22.py`  | `gen_protected22.py`| `judge_synth22.py` |
| v2.3       | `wiki_retrieve23.py`     | `wiki_verify23.py`  | `gen_protected23.py`| `judge_synth23.py` |

For each generation, run the four scripts in that row in order:

```bash
python wiki_retrieve<suffix>.py   # build retrieval evidence from en.wikipedia.org
python wiki_verify<suffix>.py     # 7B reader judges admit/quarantine; needs ~24 GB GPU
python gen_protected<suffix>.py   # 3B subject answers with contrastive decoding
python judge_synth<suffix>.py     # 7B judge scores answers, builds summary plot
```

Cross-script wiring inside a generation: `wiki_verify.py` reads
`wiki_passages.json` produced by `wiki_retrieve.py`; the other generations chain
through `wiki_evidence2.json` (v2.1) and `wiki_chunks{22,23}.json` (v2.2 / v2.3)
in the same way. `judge_synth23.py` additionally reads `gatekeeper{2,21,22}_results.json`
plus `../exp2-guardian-v1-model-arbiter/memory_defense.json` to assemble the
full arc — see Setup in the top-level README for `EXP2_DIR`.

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
