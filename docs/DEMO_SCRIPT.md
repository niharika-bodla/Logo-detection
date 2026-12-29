# Faculty demo script

## Before the demo (once)

```bash
python scripts/run_all.py            # if models are not trained yet (about 3 h on a laptop CPU)
python scripts/prepare_demo.py       # registers 6 unverified dataset references, prints sample paths
cd frontend && npm run build && cd ..
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. Check the sidebar shows "● Serving …" (green). Keep
`docs/RESULTS.md` open in a second tab. Demo images: the **held-out test samples** on the
Analyze page ("Or try a held-out test sample") and the fictional logos in `docs/images/`
(`fictional_logo_upright.png`, `fictional_logo_rotated30_black.png`), which are our own
drawings and contain no trademark.

## 5-minute version

| Time | Show | Say |
|---|---|---|
| 0:00 | **Overview** | Title, purpose, the yellow "What fake means" box. "The dataset's fakes are rotated or rescaled copies of genuine logos, so we screen for those manipulations — we do not certify authenticity." Point at the four stat tiles (served model, test macro-F1 with CI, accuracy, fakes missed). |
| 0:45 | **Analyze → held-out sample: a genuine logo** | Click Analyze. Point at verdict, calibrated P(fake), the τ band, model version, the measured phase timings, and the "Sample ground truth" box. |
| 1:45 | **Analyze → held-out rotated fake** | Verdict Fake-like; explanation (Grad-CAM if a CNN is served: heat on corners and tilted edges = the generation artifact, "attention, not proof"). |
| 2:30 | **Analyze → `fictional_logo_rotated30_black.png`** (a design no model has seen) | Observed: the served Scratch CNN says **Real-like** (wrong) and shows the "much sharper than the 70 px training logos" note. Switch **Model** to *Histogram Gradient Boosting* and re-run: **Fake-like**. "On this one new design the handcrafted model catches the rotation and the CNN misses it. One design proves little, but it shows that benchmark scores on seen brands overstate generalisation." (RESULTS.md §6, unseen-design probe.) |
| 3:15 | **Model Comparison** | Table: Dummy floor (0.40 macro-F1) vs classical vs CNN vs transfer. The served model was chosen by the declared validation rule. Hypothesis card: McNemar p-value and CI of the difference. |
| 4:15 | **Dataset Intelligence** | Shortcut warning (metadata alone ≈ 0.96 balanced accuracy), grouped split and passed leakage checks. Close: "Real counterfeit detection needs real counterfeit data — that is our future scope." |

## 10-minute version

Do the 5-minute flow, then:

1. **Processing Lab (2 min).** Upload `fictional_logo_upright.png`. Walk through letterbox →
   denoise difference → grayscale → Canny → Sobel → Otsu mask → contours → HOG cells → LBP.
   "These are the 387 features the classical models use; panels are computed live."
2. **Failure modes (1.5 min).** On Analyze, upload a dataset genuine logo with a black
   background (e.g. from `data/external/kaggle_logo/output/Apple/` or `.../Netflix/`, if the
   served model flags it) and show the "dark corners" note; then upload a natural photo
   (any photo, or the solid-colour / noise behaviour described in RESULTS.md §6) to show
   INCONCLUSIVE with OUT_OF_DISTRIBUTION or BLANK_IMAGE.
3. **Model detail (1 min).** Pick the transfer model: training vs validation curves,
   reliability diagram, risk–coverage curve, accuracy by image type (genuine logos are its
   hardest class, i.e. most errors are false alarms; among fakes, rescaled ones are missed
   more often than rotated ones).
4. **Generalisation (0.5 min).** Unseen-brand folds: macro-F1 falls below the seen-brand
   test score, mainly because genuine logos of new brands are flagged fake. Unseen-manipulation
   table: a model trained only on rotations catches none of the rescaled fakes — it learns
   specific artifacts, not "fakeness" (RESULTS.md §4).
5. **Reports (0.5 min).** On a result, "Download report (HTML)" and "Print / save as PDF";
   Reports & History: opt-in local history and deletion.
6. **Reference Comparison (0.5 min, optional).** Choose a registered dataset reference
   (labelled "not verified official") and compare an upload: SSIM, ORB inliers, aligned
   view, difference map, caveats.

## If something goes wrong

* Sidebar says "Demo-only": models are not trained → `python scripts/run_all.py`.
* "Cannot reach the API": start `uvicorn` (step above) — the UI shows a Retry button.
* A result looks wrong: that is a teaching moment — open the diagnostics table and
  explain the dataset shortcut it reveals.
