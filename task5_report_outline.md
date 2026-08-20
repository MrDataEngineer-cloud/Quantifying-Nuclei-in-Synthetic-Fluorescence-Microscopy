# Report Outline — Sections to Draft (Max 4 Pages)

I haven't written the analysis in these sections. Each one lists the question,
the concrete evidence you have on hand to point to, and an empty slot for your
own answer. Drop in your rough notes / bullet points for any section and I'll
rephrase and tighten them into report prose — same as the energy-forecasting
report.

---

## 1. Direct VLM description vs. numbers-first description
**Question:** Which is more useful vs. trustworthy, and why?
**Evidence you generated:** `compare_naive_vs_optimized()` output (Task 1) —
naive free-text vs. schema-constrained JSON; `determinism_check()` output
showing whether `modality` / `tissue_type` / `image_quality` agree across 3
runs on the same image.
**Your notes:**


## 2. Classical Otsu vs. U-Net
**Question:** How do they compare for this modality?
**Evidence:** Task 2's Otsu+morphology object counts/shape stats vs. Task 3's
trained U-Net Dice/IoU curves and the 3-sample prediction grid
(`unet_val_predictions.png`). Worth comparing behavior specifically on dense
and clustered-density images (touching nuclei) where Otsu tends to under- or
over-segment differently than a learned model.
**Your notes:**


## 3. Dice/IoU interpretation and failure modes
**Question:** What do the metrics mean and where does the model fail?
**Evidence:** `history["val_dice"]`, `history["val_iou"]` per epoch from
`train()`; qualitative failures visible in `visualize_predictions()` output;
`test_corrupted/images/*_blur.png` and `*_lowcontrast.png` as robustness
stress cases if you want to run inference on those too.
**Your notes:**


## 4. LLM hallucination and JSON as source of truth
**Question:** Where do hallucinations creep in, and why does JSON mitigate risk?
**Evidence:** Any `parse_error` entries in `test_pipeline_results.csv`;
mismatches between `n_objects_unet` (measured) and `llm_n_objects` (model-
reported) if the LLM ever states a count that disagrees with the numeric
input it was given.
**Your notes:**


## 5. Clinical readiness, auditability limits, top-priority fix
**Question:** Is this pipeline clinically ready? What can't be audited? What's
the single highest-priority change?
**Evidence:** The dataset is fully synthetic (per README.md) — worth deciding
whether/how that shapes your readiness argument. `test_pipeline_results.csv`
as the audit trail artifact itself — what it does and doesn't capture (e.g. no
model version pinning, no confidence scores from the LLM stage).
**Your notes:**

