## Findings

**Fine-tuning works.** v1 lifted micro-F1 from 0.916 to 0.992 and fully correct claims from 37% to 92%. Most of the gain
is in house conventions the prompt states but the base model applies inconsistently: diagnosis codes (restoring the
dot, `E119` → `E11.9`, F1 0.73 → 1.00) and patient names (`LAST, FIRST` → `First Last`, 0.77 → 1.00).

**Fuse the adapter before measuring speed.** With the v1 adapter loaded separately, the model was *slower* than baseline
(2.23s vs 2.07s per claim) because every token pays for extra adapter matmuls. Fused, it took 1.86s per claim, faster than
baseline because the fine-tuned model writes compact JSON (13% fewer output tokens).

**v1 regression: billing NPI (0.988 → 0.942).** 15 of 18 errors were in the unseen fax format ("Attending NPI … |
Referral NPI …"). In 3 of 4 training formats the referring NPI came *before* the billing NPI, so the model partly
learned "take the last NPI". This is shortcut learning, found by error analysis.

**v2 fixed the NPI shortcut.** Training data with NPI labels and order varied (50/50) cut fax-format NPI errors from 15
to 1, without the held-out "Attending/Referral" wording ever appearing in training. Fully correct claims rose to 93.3%
(unseen formats: 88.0% → 90.0%).

**v2 introduced repetition loops.** 11 of 300 v2 outputs (v1: 1) were invalid JSON. 10 of them are greedy-decoding loops
that repeat one diagnosis code (`"R05.9", "R05.9", …`) until the 600-token limit, 7 of them in the unseen voicemail
format. An invalid output zeroes every field of that claim, so v2's micro-F1 without retry (0.978) is below v1's.

**Retry on invalid JSON (measured on all 300 claims).** When an output fails to parse, regenerate once with repetition
penalty 1.1; claims that parse the first time are untouched. v2 + retry: 96.0% of claims fully correct (94.0% on unseen
formats), micro-F1 0.991, billing-NPI F1 0.997, 3.7% of claims retried, 2.04s per claim. v1 + retry: 92.3% fully correct
(88.0% unseen), micro-F1 0.993, 0.3% retried, 1.82s per claim. Of v2's 11 retries, 8 became fully correct and 2 stayed
invalid. **Retry can invent values:** on claim 193 the retry produced valid JSON with two diagnosis codes the document
never mentions (one, G0439, is a procedure code). Validity is not correctness, so pair retry with code-set lookups.

**Recommendation.** Deploy v2 with retry plus a validation layer. It gets the most claims fully right and fixes the NPI
shortcut, which is a business-critical field (the wrong NPI routes payment to the wrong provider). v1 is about 11% faster
and slightly higher on micro-F1, but it picks the referring NPI on unseen layouts.

**Remaining errors** are mostly codes read out digit by digit ("J 1 1 0 0" → `J11100`) and the rare looped output. Both
are catchable with code-set validation; a v3 could add spoken-digit examples to the training data.

**Takeaways**
- Micro-F1 and document exact-match can disagree. v2 gets more claims fully right but fails harder on a few.
  Pick the metric that matches the business cost (here, probably fully correct claims plus the invalid-output rate).
- Fixing one failure mode can surface another. Re-run the whole test set after every change and compare per field.
- Production needs a validation layer regardless of the model: JSON/schema check, retry on failure, code-set and
  sum checks, and a human review queue.
- Check example stories against the data before presenting them: the base model never added a prior balance into the
  total on any of the 300 claims, though that was a plausible-sounding failure.

**Caveat:** the data is synthetic. Expect smaller gains on real claims; validate on a de-identified real sample.
