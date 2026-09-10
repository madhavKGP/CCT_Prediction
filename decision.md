# Decision log

Chronological record of decisions made on this project and why. Newest
entries at the bottom. See `flow.md` for what the pipeline looks like
right now; this file is for *why* it got that way, plus what was
considered and deliberately not done.

---

**Move the XGBoost track to its own branch.**
Two separate model tracks (per-phase XGBoost classifiers/regressors, and
the PINN/MTL neural network) were living in the same directory tree.
Split into a dedicated `xgboost` branch; `main` keeps the PINN/MTL track
only, so neither clutters the other's history or files.

---

**Audit the raw data and the existing ANN_PINN.ipynb pipeline before
changing anything.**
Found in the raw data: 3 exact duplicate rows, 25 conflicting
alloy/diameter records that disagree by 1-10°C (a real noise floor from
however the source CCT diagrams were digitized — no model can beat this),
sentinel zeros ("phase absent") mixed into otherwise-continuous
temperature columns, `AI` (aluminium) zero in 98% of rows, `Bar diameter
(air)` and `log_cooling` perfectly redundant (Spearman = -1.0 exactly).
Found in the pipeline: the train/test split was a random row split, which
leaks information because each alloy has 14 rows (one per bar diameter) —
some of an alloy's rows end up in "test" while its siblings are in
"train," so the model partly memorizes rather than generalizes. Also
found: the y-scaler is fit across sentinel-zero rows (inflates std 2-8x),
and the physics-loss penalty checks start>finish in *scaled* temperature
space, where that ordering doesn't reliably hold even for correct rows
(measured 30-60% of genuinely-correct rows "fail" the penalty).
Full writeup: `reports/CCT_Data_Model_Audit.html`.

---

**Deep-verify the physics in the raw data before trusting it further.**
Composition-only formulas (Andrews Ms, Steven-Haynes Bs) don't match the
raw data well, and Ms swings by up to 160°C for the *same* alloy across
cooling rates — looked like a possible data error. Decomposed it: the
swing is explained by real carbon-partitioning physics (when ferrite/
pearlite form first, they enrich the remaining austenite in carbon, which
correctly lowers its Ms/Bs). OLS decomposition confirmed prior-phase
presence explains more of the residual (R²=0.47) than cooling rate alone
(R²=0.35). Conclusion: the dataset reflects real continuous-cooling
metallurgy, not synthesized from a simplistic formula — trust it.

---

**Reorganize the project structure.**
Ten+ overlapping Excel/CSV data variants (`Data/`, `Data/old/`, `Data2/`),
three near-duplicate notebooks, and scattered model-output files made it
unclear what the source of truth was. Consolidated to one canonical raw
file (`data/raw/cct_data.xlsx`) and a `src/` package replacing the
copy-pasted notebook logic. Everything superseded was *moved* to
`data/archive/` or `notebooks/`, not deleted — none of it was ever
git-tracked (the old `.gitignore` already excluded `Data/`, `*.csv`,
`*.xlsx`), so deleting it would have been unrecoverable. Full rationale in
`README.md`.

---

**Adopt fix #1 (drop dead/redundant features) and fix #2 (bigger
network), measured in isolation.**
Rather than bundling every known issue into one change, these two were
implemented and measured alone, on the honest alloy-grouped split, with
everything else (target scaling, physics-loss behavior) left exactly as
the original pipeline had it. Result: MAE 25.41°C → 24.40°C (-4%), F1
0.910 → 0.913 (`reports/experiment_results.json`). Decision: keep both in
the `improved` config. The y-scaler-on-zeros and physics-loss-space
issues found in the audit are real bugs but were deliberately *not* fixed
here, so this comparison isolates just these two changes and doesn't get
credit for fixing something else at the same time.

---

**Researched further improvement ideas; not yet implemented.**
Looked at published approaches for this exact problem (physics-informed
CCT modeling, TabPFN/TabM for small tabular data, MMoE/PLE for uneven
multi-task heads). Two ideas were prototyped ad hoc (not in `src/` yet)
and looked promising in a scratch experiment:
  - **Metallurgical-prior features**: add the classical formulas (Andrews
    Ms, Steven-Haynes Bs, Andrews Ae3, Grossmann ideal critical diameter,
    carbon equivalent) as extra *input* columns, rather than as a loss
    constraint. Loss-constraint version was nearly inert (see above);
    feature version measurably helped in the scratch test.
  - **5-seed ensembling**: train the same config 5 times with different
    random seeds, average the predictions. Standard variance-reduction,
    no new data required.
Status: paused mid-implementation once (to write this log and `flow.md`
first), then resumed and merged. `add_metallurgical_priors()` lives in
`src/data.py` (verified the dataset's temperatures are in Celsius before
adding it -- the formulas' constants are also Celsius-based, so they line
up directly, no conversion needed). `fit_ensemble()` / `predict_ensemble()`
live in `src/train.py`. A third `run_experiment.py` config combines both
on top of the #1+#2 changes above.

Measured on the same honest alloy-grouped CV: MAE 25.41°C → 22.79°C
(-10.3%), F1 0.910 → 0.915, AUC 0.972 → 0.974 — both classification and
regression improved together, not a regression/classification trade-off.
This confirms the earlier ad hoc scratch-test finding, now measured in the
organized codebase.

Per-phase breakdown revealed the average masks an uneven picture: Ferrite,
Pearlite, and Martensite all improved on both classification and
regression across every change. **Bainite did not** — its F1 slightly
*regressed* (0.867 -> 0.858) even though its MAE improved (32.2C ->
29.9C). Bainite is also the worst-performing phase in every configuration
(F1 ~0.86 vs 0.92-0.95 for the others; MAE ~30-32C vs 19-25C for the
others) and has the fewest positive examples (638, vs 589-811 for the
others). Flagged for a deeper investigation (see the next entry).

---

**Retain the independent 1-D heat-transfer cooling experiment.**
The empirical `log_cooling` feature is deliberately excluded from the
calculation. `experiments/cooling_rate/heat_transfer_cooling.py` models each
bar as a long cylinder with radial conduction, surface convection, and
surface radiation. Thermally thin bars (`Bi < 0.1`) use lumped capacitance;
thicker bars use an explicit radial finite-volume solution. It produces
centre cooling rates over 800-700 C, 700-500 C, and 800-500 C, plus the
diffusion feature `alpha / R^2`.

The quick two-fold, 20-epoch grouped diagnostic compared a model without the
empirical cooling feature against the same model with these four independent
features. Overall MAE improved from **43.68 C to 40.27 C**; Bainite MAE
improved from **50.42 C to 46.19 C**; Bainite F1 improved from **0.645 to
0.746**. This is promising but not definitive because the diagnostic uses
fewer folds and epochs than the production benchmark. Keep the experiment
separate until a full five-fold run confirms the gain. The derivation,
assumptions, and limitations are documented in
`experiments/cooling_rate/README.md`.

---

**Installed a CUDA-enabled PyTorch build and wired src/ to use the GPU
when available.**
The user has an RTX 4060 (8GB, CUDA 13.2 driver); the installed PyTorch
was the CPU-only build (`2.12.0+cpu`), so the GPU was never actually being
used despite being present. Installed `torch 2.13.0+cu132` and added a
`DEVICE` auto-detect in `src/model.py` (falls back to CPU if no GPU is
visible), threaded through `fit_model`/`fit_ensemble`/`predict_numpy`.

Benchmarked honestly before declaring this a win: one fold, 157 epochs,
128/64 network — **26.0s on CPU vs 28.0s on GPU, essentially a wash** (GPU
marginally slower). At this model's size (a few thousand parameters,
batch size 32, ~30 batches/epoch) the per-batch overhead of moving data to
the GPU and back outweighs the tiny amount of actual matrix-multiply work
saved. The code is now GPU-capable and will use it automatically if this
pipeline is later run with a much larger model, but don't expect it to
speed up *this* one. `torchvision` reports a version mismatch after this
install (it wants `torch==2.12.0`) — harmless, this project doesn't use
`torchvision` anywhere.

---

**Downloaded and assessed the free 1951 US Steel "Atlas of Isothermal
Transformation Diagrams" (archive.org, Public Domain) as a candidate to
grow the dataset -- verdict: not usable, wrong diagram type.**
Researched free sources for more CCT data (the model is trained on only
105 alloys from one literature source). The only genuinely free, Public
Domain item found was this 1951 atlas -- a second archive.org item that
claimed to cover both isothermal and continuous-cooling diagrams turned
out to be access-restricted (controlled digital lending) on closer check,
not actually bulk-downloadable.

Downloaded the atlas's OCR text (139 KB) and text-layer PDF (8.8 MB) into
`data/external/atlas_1951_us_steel/` (kept separate from `data/raw/` --
never merged into the trained-on dataset) and read through it. Its own
introduction settles the question: "This type of diagram... constitutes
the so-called isothermal transformation diagram (I-T diagram, TTT diagram,
or S-curve)... shows the time required for austenite to begin to
transform... at any constant temperature." That's **TTT** (time at a held
constant temperature) -- a different independent variable from our
dataset's **CCT** basis (`Bar diameter (air)` / `log_cooling`, i.e.
temperature reached during *continuous* cooling at a given rate). Also
covers only ~87 distinct compositions with simpler element sets (e.g.
`C-0.89% Mn-0.29%` for one entry) than our 9-element schema.

Not usable as direct additional rows. Would require converting isothermal
curves to continuous-cooling equivalents (e.g. via the Scheil additivity
rule) to produce anything schema-comparable -- a real modeling task with
its own approximation error, not a data-entry task, and a separate
decision from "grow the dataset" if ever pursued. Left the downloaded
files in `data/external/` rather than deleting them, in case they're
useful later for something other than direct row augmentation (e.g. cross-
checking the metallurgical-prior formulas' constants against a primary
source). No merge into `data/raw/cct_data.xlsx` was made.
