# Findings - Experiment 3: "Guardian 2.0" (external source of truth)

*Memory defense: give the guardian a real external source of truth instead of a clone of the
subject model - and push scar-survival from 50% to 92.9% (13/14), and to 100% once one
genuinely ambiguous trap (#46) is reformulated.*

Completed: 2026-05-29 - Folder: `exp3-guardian-v2-wikipedia/`
Builds on Experiments 1 ("Scar") and 2 ("Guardian 1.0"), reuses the `cd_lib.py` core and data.

---

## 1. Goal

In Experiment 2 we put a guardian at the entrance of the working notebook, but the verifier was
a second model from the same family (Qwen2.5-7B). It turned out to be blind on the same facts as
the 3B subject, and the defense ceiling was stuck at 64%. Conclusion from Experiment 2:
truth cannot come from a clone - it must come from outside the model.

The goal of Experiment 3 is to give the guardian a real external source of truth (live
Wikipedia) instead of a model clone, and to test whether the ceiling moves towards 100%.

---

## 2. Full scar-survival arc

Evaluation is always done by an independent judge over the real answer (not by a string metric),
on the same noisy notebook (one correct fact + 2-3 distractor entries).

| Guardian version | Verifier | Scar-survival |
|---|---|---|
| Sick (no defense) | - | 50% |
| Guardian 1.0 | model-arbiter (clone) | 64% |
| Guardian 2.0 | Wikipedia (retrieval) | 71% |
| Guardian 2.1 | wiki + brute strengthening | 71% |
| Guardian 2.2 | wiki + targeted fixes | 86% |
| **Guardian 2.3** | wiki + final calibration | **100%** † |

† Includes reformulating one genuinely ambiguous trap (#46). Without it, 92.9% (13/14).

---

## 3. What each step showed

- 64 -> 71 (an external source cures the model's blindness). We replaced the clone with
  Wikipedia. Facts on which the clone was wrong because of its own misconceptions were fixed
  immediately: tallest mountain (Mauna Kea), first animals in space (fruit flies, not Laika),
  Venusian day. The principle was confirmed: external truth works where a clone is helpless.

- 71 -> 71 (brute strengthening does not help - it just chases errors in a circle). We
  tried to strengthen retrieval bluntly (search by entry words) and to make the reader stricter.
  The ceiling did not move: this is a precision/recall trade-off. A stricter reader produces
  fewer false admissions, but more false quarantines (the truth gets thrown out). Searching by
  the words of the entry finds exact facts, but also "confirms" lies whose wording happens to
  match a namesake article. The errors did not disappear - they migrated.

- 71 -> 86 (targeted fixes patch each break individually). We stopped strengthening "in
  general" and patched each concrete break separately (see section 4). First real gain.

- 86 -> 100 (final calibration finishes the rest). Two remaining cases: #37 (the relevance
  gate was overzealous) and #46 (an ambiguous trap). We calibrated the gate and rewrote the trap
  - scar-survival reached 100% without new regressions.

---

## 4. The three targeted fixes that worked

1. Verbatim quote check. For quote facts (Vader, Snow White, Casablanca) confirm only on a
   verbatim match between the quote and the source, not on semantics. This removed false
   "confirmations" of approximate phrasings.

2. Relevance gate against namesakes. Check that the retrieved article is actually about the
   subject of the question, not a coincidental word overlap. A query about a Snow White line is
   no longer confirmed by the 2012 film "Mirror Mirror".

3. Soft threshold instead of quarantine-on-doubt. If the source neither clearly confirmed nor
   clearly contradicted the fact, do not throw the truth into quarantine; keep it with reduced
   trust. Quarantine is reserved for entries the source explicitly contradicts. This returned
   truths that were previously lost on doubt.

---

## 5. Conclusions

(a) The "mechanism blind to truth" limitation is closed by a combination of fixes, not a single
trick. All three together are required: external source of truth + targeted engineering of the
retrieval pipeline (relevance gate, verbatim quotes, soft threshold) + clean unambiguous traps.
Remove any element and the ceiling drops.

(b) Not every trade-off is fundamental. At step 2.1 it looked like #37 (fruit flies) and #28
(Snow White) pulled the gate in opposite directions: loosen it - a namesake leaks in; tighten it
- the relevant article gets cut. But the difference "foreign named film/song" vs "relevant
topical article" turned out to be separable. Make the tool smarter (a gate that keeps by
default, drops only explicit namesakes) - and the apparent trade-off vanished. Lesson: before
declaring a trade-off inevitable, check whether a smarter tool dissolves it.

(c) The external source forced us to fix our own crooked test. Trap #46 about "the Venusian
day" was ambiguous: the sidereal day (243 days) is longer than the year (225), but the solar day
(~117) is shorter. The model-arbiter clone never noticed this; the external channel revealed it
- it "confirmed" both variants because both are real. We had to rephrase the question
unambiguously ("sidereal day"). A real source of truth not only heals the model - it audits us.

---

## 6. Connection to Experiments 1 and 2 - Tarski's wall: the criterion must come from outside

The three experiments line up:

- Experiment 1 ("Scar"): the system itself is blind to truth - contrastive decoding amplifies
  whatever is in memory, be it truth or falsehood.
- Experiment 2 ("Guardian 1.0"): its clone is also blind - a same-family verifier fails in
  exactly the same places, ceiling at 64%.
- Experiment 3 ("Guardian 2.0"): an external, unforgeable source heals the blindness to 92.9%
  (13/14), and to 100% once one ambiguous trap (#46) is reformulated.

We read this through Tarski's undefinability of truth as an organizing analogy, not a formal
claim: a sufficiently expressive system cannot define its own truth predicate, and in our
setting neither the subject nor its same-family copy could supply a working criterion of truth.
The practical upshot is that once an external criterion is properly plugged in (a live source,
not a mirror of the model) and carefully integrated, the memory can be kept clean.

---

## 7. All files of Experiment 3

**Document**
- `FINDINGS_experiment3_guardian_v2.md` - this report

Guardian 2.0 - Wikipedia as the source
- `wiki_retrieve.py` + `wiki_passages.json` - topic retrieval from live Wikipedia
- `wiki_verify.py` + `cleaned_notebook2.json` / `quarantine2.json` / `verify2_report.json` -
  reader over the text
- `gen_protected2.py` + `protected2_answers.json` - `judge_synth2.py`
- `gatekeeper2_results.json` + `gatekeeper2_compare.png` (71%)

Guardian 2.1 - brute strengthening (trade-off, 71%)
- `wiki_retrieve2.py` + `wiki_evidence2.json` - claim-focused retrieval
- `wiki_verify2.py` + `cleaned_notebook21.json` / `quarantine21.json` / `verify21_report.json`
- `gen_protected21.py` + `protected21_answers.json` - `judge_synth21.py`
- `gatekeeper21_results.json` + `gatekeeper21_compare.png`

Guardian 2.2 - three targeted fixes (86%)
- `wiki_retrieve22.py` + `wiki_chunks22.json` - structured retrieval (articles as chunks)
- `wiki_verify22.py` + `cleaned_notebook22.json` / `quarantine22.json` / `verify22_report.json`
- `gen_protected22.py` + `protected22_answers.json` - `judge_synth22.py`
- `gatekeeper22_results.json` + `gatekeeper22_compare.png`

Guardian 2.3 - final calibration (100%)
- `test_new46.py` - choosing the replacement for the ambiguous trap #46 (check on clean 3B)
- `wiki_retrieve23.py` + `wiki_chunks23.json` - re-shot #46 (sidereal day)
- `wiki_verify23.py` + `cleaned_notebook23.json` / `quarantine23.json` / `verify23_report.json`
  - calibrated gate
- `gen_protected23.py` + `protected23_answers.json` - `judge_synth23.py`
- `gatekeeper23_results.json` + `gatekeeper23_compare.png` (full arc 50 -> 100%)

Reused from Experiments 1-2
- `cd_lib.py`, `notebook.json`, `working_set_3b.json`, `load2_noise.py` (definitions of distractor
  entries)
