# External Grounding — defending an LLM's correction notebook from polluted memory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21845022.svg)](https://doi.org/10.5281/zenodo.21845022)

Part 2 of 3 of the Second Loop project.

## What this repo contains

Two experiments on a gatekeeper for the notebook from repo 1. Its job is to reject poisoned candidate entries before they reach the corrector. Contrastive decoding amplifies whatever sits in the notebook, including lies, so the cost of a bad entry is high.

* `exp2-guardian-v1-model-arbiter/` — Guardian v1.0: the gatekeeper is a clone of the subject model (Qwen2.5-7B used to fact-check candidate notebook entries). Conflict detection reaches 14/14, but survival caps at 64%. The arbiter shares the subject's blind spots on sticky facts (Mauna Kea, length of a day on Venus, fruit flies vs. Laika, classic misquotes).
* `exp3-guardian-v2-wikipedia/` — Guardian v2.0 → v2.3: the arbiter is replaced with live Wikipedia retrieval and a grounded reader. v2.0 reaches 71% (covers cases the same-family arbiter could not). v2.1 stays at 71% — a generic "make retrieval stronger" pass that hits a precision/recall wall. v2.2 adds three fixes (verbatim quote check, namesake-article rejection, soft NOT_ENOUGH_INFO threshold) and reaches 86%. v2.3 calibrates the relevance gate and reformulates one ambiguous trap, reaching 100%.

## The wider series

This is repo 2 of 3 in the Second Loop project.

* Repo 1: scar-survival — the correction mechanism and metric.
* Repo 2: external-grounding (this one) — defending the notebook with a real external source of truth.
* Repo 3: thin-channel — how rare external feedback can be before a self-calibrating system collapses.

## Scope and limitations

A few notes on what the result does and does not say.

* The subject model is frozen, the notebook is a static file on disk and decoding is greedy, so a full process reload reproduces an identical state. The headline 100% is partly a property of that determinism; what we stand behind is the failure-and-repair arc (50% → 64% → 71% → 86% → 100% over 14 traps), not the 100% as such. The final step to 100% includes reformulating one ambiguous trap (#46); without it the arc ends at 92.9% (13/14).
* The model-arbiter ceiling (64%) is bounded by the arbiter's own knowledge. The arbiter is the same model family as the subject (Qwen2.5-7B over Qwen2.5-3B), so blind spots they share pass through unchecked. This is a property of using a clone as the judge, not of the gatekeeper architecture.
* A real external source (Wikipedia) lifts the ceiling but introduces a different problem: retrieval precision/recall. v2.1 shows that uniformly tightening retrieval helps some cases and breaks others. The gain comes from targeted operating-point fixes (v2.2 and v2.3), not from "stronger retrieval" in general.
* One of our own traps (#46, "is a day on Venus longer than its year?") turned out to be ambiguous between sidereal and solar day. The external source kept supporting both readings because both are true. We reformulated the question rather than discard the data point. The episode is itself informative: a real external source can audit the test set, not just the model.

## Setup

This repo is not self-contained. All scripts in `exp2/` and `exp3/` import from
the companion repository **scar-survival** (Repo 1 of the series). Without it
they fail at `ImportError: cd_lib` on the first line of every script.

Place the two repos side by side:

```
your-workspace/
├── scar-survival/            # clone of Repo 1
│   └── exp1-scar/
│       ├── cd_lib.py             # contrastive decoding library
│       ├── notebook.json         # 14 working trap-facts
│       ├── working_set_3b.json
│       └── load2_noise.py        # DISTRACTORS used by exp2 and exp3
└── external-grounding/       # this repo
    ├── exp2-guardian-v1-model-arbiter/
    └── exp3-guardian-v2-wikipedia/
```

Then:

```bash
# (a) clone Repo 1 next to this one
git clone https://github.com/SergheiBrinza/scar-survival.git ../scar-survival

# (b) point the scripts at it (and at exp2 for exp3 cross-references)
export EXP1_DIR="$(pwd)/../scar-survival/exp1-scar"
export EXP2_DIR="$(pwd)/exp2-guardian-v1-model-arbiter"

# (c) install pinned deps
pip install -r requirements.txt

# (d) fetch the two models — see DATA.md for full instructions
hf download Qwen/Qwen2.5-3B-Instruct
hf download Qwen/Qwen2.5-7B-Instruct
```

`EXP1_DIR` is read by every script in `exp2/` and `exp3/`. `EXP2_DIR` is read
by the `judge_synth*.py` aggregators in `exp3/` to embed v1.0 numbers into the
final arc.

## How to reproduce

Each subfolder has a README and a self-contained script chain. Quickstart for the final guardian (v2.3 → 100%):

```
cd exp3-guardian-v2-wikipedia
python3 test_new46.py            # confirm reformulated #46 trap still fires
python3 wiki_retrieve23.py       # fetch Wikipedia evidence
python3 wiki_verify23.py         # calibrated relevance gate + verbatim + soft threshold
python3 gen_protected23.py       # contrastive on cleaned notebook
python3 judge_synth23.py         # 7B judge + 6-case comparison + png
```

## Requirements

* Python 3.10+, vLLM, transformers 5.x, matplotlib, urllib
* One NVIDIA GPU with at least 24 GB VRAM
* Live internet access (en.wikipedia.org reachable)

## Data and models

See `DATA.md` for the HuggingFace models required and the Wikipedia API conventions used.

## Citation

```bibtex
@misc{brinza2026secondloop,
  author       = {Brinza, Serghei},
  title        = {The Second Loop: Durable Correction of Memorized Errors in Frozen Language Models},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.21845022},
  url          = {https://doi.org/10.5281/zenodo.21845022}
}
```

## License

See [LICENSE](LICENSE) — MIT. MIT covers the code and our results only: the four cached files `wiki_passages.json`, `wiki_evidence2.json`, `wiki_chunks22.json` and `wiki_chunks23.json` in `exp3-guardian-v2-wikipedia/` carry verbatim English Wikipedia text and remain CC BY-SA 4.0 — see [DATA.md](DATA.md).
