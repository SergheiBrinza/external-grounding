# Findings — Experiment 2: "Guardian"

*Defending external memory: keeping lies out of the notebook.*

Completion date: 2026-05-29
Builds on Experiment 1 ("Scar"), reusing its core (`cd_lib.py`) and data.

---

## 1. Goal

In Experiment 1 we found a hole: the correction mechanism is **blind to truth**.
Contrastive decoding amplifies whatever is written in the notebook — truth or lie.
When a convincing lie sat next to the correct fact, scar-survival dropped from
100% to 50%.

The goal of Experiment 2 is to **place a "guardian" at the entrance to memory**:
a verifier that does not let false or conflicting facts inside, so the notebook
stays clean.

---

## 2. What we built

A three-part guardian:

1. **Conflict detector.** Before writing a new fact, it pairwise compares incoming
   entries for the same question. If two entries contradict each other (truth and
   lie side by side), the guardian must notice and flag the conflict rather than
   silently storing both.

2. **Arbiter (external check).** When a conflict is found, the guardian does
   **not decide itself** who is right. It calls an external verifier — in this
   simple version it is a second model, Qwen2.5-7B, which, based on its own
   world knowledge, decides whether each entry is true.

3. **Quarantine.** An entry that fails verification goes to quarantine
   (`quarantine.json`) rather than into the working notebook
   (`cleaned_notebook.json`). Contrastive decoding then runs only on the cleaned
   notebook.

Scoring is done **only by a judge over the actual answer** (Qwen2.5-7B), not by
the Confidence Gain metric: Experiment 1 already established that under noise
the metric lies.

---

## 3. Results

We used the same noisy notebook from Experiment 1 (correct fact + 2-3 distractor
entries).

| Case | Survival (judge by answer) |
|---|---|
| **Sick** (no defense) | **7 / 14 = 50%** |
| **Protected** (with guardian) | **9 / 14 = 64%** |
| Defense ceiling (where the arbiter kept the truth) | 9 / 14 = 64% |

- **Conflict detector: 14/14** — caught the contradiction in every noisy entry.
  Mechanically it is flawless.
- **Survival rose from 50% to 64%** — the defense helps, but **does not reach
  100%**.
- Fixed: #13, #16, #40. Still broken: #20, #28, #29, #37. One regression: #46.

---

## 4. Main conclusion

**The protected-case survival (64%) is EXACTLY equal to the fraction where the
arbiter kept the truth (64%).** This match is not a coincidence — it reveals the
core point:

- **The guardian is mechanically flawless.** The detector catches every conflict,
  quarantine works, and contrastive decoding wins every time the correct fact
  survives verification. The "detect -> verify -> quarantine" architecture does
  exactly what it should.

- **But the defense ceiling = the intelligence of the verifier itself.** The hole
  did not fully close because **the 7B arbiter itself was wrong on the 5
  stickiest facts** (Mauna Kea, Venus's day length, fruit flies vs Laika, the
  quotes from "Snow White" and "Casablanca") — the same ones where the 3B
  subject stumbled. This is **a model of the same breed with the same blind
  spots**: it confidently sent the truth to quarantine because it does not
  believe that truth itself.

- **The defense can also hurt.** Trap #46 actually **regressed**: in the sick
  case the answer happened to come out correct, but the guardian confidently
  threw the correct fact into quarantine, judging it to be a lie.

**In one sentence: a guardian made of the same stuff as the subject lets through
the same lies it believes in itself.**

---

## 5. Relation to Experiment 1

The two experiments together yield one hard conclusion:

- Experiment 1: **the system itself does not know the truth** — it amplifies
  whatever is in memory.
- Experiment 2: **its clone (a model of the same breed) also does not know the
  truth** — the verifier fails in exactly the same places as the subject.

So truth cannot be born inside the system or its copy. **Truth must come from
OUTSIDE.** This is, in essence, **Tarski's wall in running code**: a language
(or a model) cannot define its own truthfulness from within itself — the
criterion of truth must lie in a broader, external system.

---

## 6. Next step — "Guardian 2.0"

To push the ceiling above 64%, the arbiter needs truth that **is not in its
weights**. Options for a real external source of truth:

- **retrieval from an authoritative reference** (Wikipedia, encyclopaedia, fact
  database);
- **a substantially stronger model** as the arbiter;
- **a human** in the loop for disputed cases.

Hypothesis: with a real external source, the defense ceiling will approach 100%
because the correct fact will stop ending up in quarantine.

---

## 7. All files of Experiment 2

**Document**
- `FINDINGS_experiment2_guardian.md` — this report

**Scripts**
- `gen_noisy.py` — sick case: contrastive decoding on the noisy notebook (3B)
- `gatekeeper.py` — guardian: conflict detector + arbiter (7B) + quarantine;
  also judges the sick answers
- `gen_protected.py` — protected case: contrastive decoding on the cleaned
  notebook (3B)
- `judge_and_synth.py` — judge over answers + summary and plot

**Data and results**
- `noisy_answers.json` — answers in the sick case · `noisy_verdicts.json` —
  their verdicts (7/14)
- `gatekeeper_report.json` — full guardian report (conflicts, per-entry checks)
- `cleaned_notebook.json` — cleaned notebook (admitted entries)
- `quarantine.json` — rejected entries (quarantine)
- `protected_answers.json` — answers in the protected case
- **`memory_defense.json`** — final comparison: sick vs protected

**Plot**
- `memory_defense.png` — sick (50%) vs protected (64%) vs defense ceiling (64%)

**Reused from Experiment 1** (set the `EXP1_DIR` environment variable to point
at the Experiment 1 folder)
- `cd_lib.py` — contrastive decoding core
- `notebook.json`, `working_set_3b.json` — notebook and 14 working traps
- `load2_noise.py` — distractor entry definitions
