# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

UFMG "Projeto Orientado em Computação" (POC) research code: recovering guitar effect
parameter settings from audio. POC I reproduced Hinrichs et al. (CNN regression over
audio features) on a more realistic dataset derived from the Rossi et al. recordings.
POC II asks whether those models generalize to *other implementations* of the same
effect (`gefx.crossimpl`).

Reference material lives in `documents/`: `hinrichs_transcription.md` and
`rossi_transcription.md` (paper transcriptions) plus the `*.tex` Portuguese
proposals/reports. Code comments, docstrings and CLI help are in Portuguese; match that
when editing.

## Setup and commands

```bash
source .venv/bin/activate      # existing venv (Python 3.12, TF 2.21 + CUDA)
pip install -e .               # installs the `gefx` package and the `gefx` CLI
```

`src/gefx/` is a real installable package — there is no `sys.path` hack and no
requirement to run from the repo root. Everything goes through one CLI:

```bash
gefx render-dataset --output-dir datasets/default --samples-per-file 56
gefx train --config experiments/base.yaml --feature Spec --results-root results/my_run
gefx train --dataset-root datasets/default --chain-key distortion   # single chain
gefx evaluate --results-root results/my_run
gefx compare-features --results-base results/feature_runs

bash scripts/run_model_features.sh        # full sweep -> results/feature_runs/<FEATURE>/

# Cross-implementation study (needs the VST3s in plugins/real/)
gefx cross-impl render --arm pedalboard --arm lsp --n 300
gefx cross-impl eval --feature Spec --models-root results/second_main_run

# Discover a third-party plugin's parameters / knob→physical-unit mapping
gefx inspect-plugin plugins/real/ChowCentaur.vst3
gefx inspect-plugin plugins/real/ChowPhaserMono.vst3 --sweep lfo_freq
```

There is no linter or build step. `pytest` (config in `pyproject.toml`, dev deps under
the `dev` extra) runs a fast unit suite over the pure logic and the on-disk formats — no
GPU, no VST3, no fixture bigger than a `tmp_path`. `validate_sidecar_integrity`
(`gefx/data/metadata.py`, run automatically at the start of every training run) remains
the consistency check on a *dataset*, which the suite does not touch.

## Experiment configuration

An experiment is a YAML file (`experiments/base.yaml` reproduces the POC I setup) with
three sections — `dataset`, `architecture`, `train` — mapped to dataclasses in
`gefx/config.py`. Precedence is **dataclass default → YAML (`--config`) → explicit CLI
flag**; a flag left unset never overrides the YAML. Unknown sections or keys raise rather
than being silently ignored.

Every run writes `<results-root>/run.json` with the resolved config, the git SHA, a
timestamp and the per-chain metrics, and each chain's `metrics.json` records the
architecture that produced it.

Seeds: there are three, deliberately named apart because CLI overrides are flat — a field
name shared by two sections would be written to both at once. `dataset.render_seed`
picks the audio segments and the parameter vectors (i.e. the data); `train.split_seed`
picks the test rows; `train.seed` fixes `random`, `numpy` and Keras (weight init, dropout,
batch order). `--seed` on `train` sets the last one, `--seed` on `render-dataset` sets the
first. `train.seed` alone is *not* enough for two runs to match bit for bit on GPU —
residual nondeterminism is around 1e-4 — so `--deterministic` additionally enables
TensorFlow's deterministic kernels (verified to give identical predictions, at a cost in
speed). `train.seed` is set *once*, before the chain loop (`training/trainer.py`), so
chain k's initialization depends on what the chains before it consumed: `--chain-key X`
alone does not reproduce chain X of a full sweep. Kept as is (2026-10-31, the user wants
POC I untouched).

The sidecar's `random_seed` column is drawn after the render and reproduces nothing (the
segment and the parameters come from the per-file `SeedSequence`); it is informational
only. Kept as is: moving the draw would change the RNG contract below.

`render_seed` reproduces a dataset only *together with the exact contents of the input
directory*: the spawned `SeedSequence` children are zipped against the sorted wav list, so
inserting a file anywhere but at the end re-seeds every file after it.

`dataset.legacy` (and `--legacy` on `evaluate` / `cross-impl render`) restores two older
conventions: alphabetically sorted `effect_presence`/`raw_parameter_dict` in the sidecar,
and alphabetically sorted parameter rows in `parameter_metrics.csv`. Both default to
catalog/target order now. `experiments/base.yaml` sets `legacy: true`, so re-rendering the
POC I dataset or re-running `gefx evaluate --legacy` reproduces the committed artifacts
byte for byte.

## Architecture

Pipeline: **render → cache features → train per chain → evaluate**. Each stage
communicates through files on disk, not through function calls.

**`effects/catalog.py` is the single source of truth.** `EFFECT_PARAMETER_RANGES`
defines every effect, its parameters, their `[min, max]` physical ranges, and whether
each parameter is predicted (`"predict": False` means it's held fixed and excluded from
the target vector). Parameters are stored **normalized to [0,1]** everywhere; raw
physical values are derived from the ranges. Adding or reordering entries here silently
invalidates existing datasets and trained models, since the target vector's length and
ordering come from it.

A *chain* is an ordered list of effects identified by a `chain_key` — the effect names
joined by `__` (e.g. `distortion__chorus__slapback_delay`). Chain keys are directory
names in both datasets and results. `EFFECT_CHAINS` = every single effect, plus the
three stacked subsets of `CANONICAL_EFFECT_CHAIN_ORDER`.

**`data/render.py`** loads each clean wav, picks a random segment, loudness-normalizes
(pyloudnorm, −26 LUFS via `gefx/audio.py`), renders it through a Pedalboard chain with
randomly sampled normalized parameters, normalizes again, and writes
`<output-dir>/<chain_key>/<file>.wav` plus a single `metadata.csv` sidecar at the dataset
root. Parallelized per source file with `ProcessPoolExecutor`; determinism comes from a
`SeedSequence` spawned per file, so results are stable regardless of completion order.
**The order of RNG draws inside `render_source_file` is part of the contract** — changing
it changes the dataset produced by a given seed. Rendered filenames carry a binary
effect-presence suffix (`les_bridge_fing01__10000000__s0000.wav`).

**`data/`** is the reader and cache layer, split by concern: `features.py` (extraction),
`cache.py` (`.npy` + `file_names.json`), `metadata.py` (sidecar), `dataset.py`
(`load_chain_dataset`; for POC II, `FeatureStore`). On first use of a (chain, feature) pair the features are
extracted for every wav in the chain folder and cached **next to the audio, inside the
dataset**. `file_names.json` is the canonical row ordering: `y` is built by looking each
cached filename up in `metadata.csv`, so cache and sidecar must stay in sync. Delete the
`.npy`/`file_names.json`, or pass `--rebuild-cache`, after changing feature extraction.
Features: `Spec` (rescaled STFT magnitude), `MFCC40`, `Chroma`, `GFCC40` (spafe,
resampled to 16 kHz and axis-swapped).

**`training/`** trains one small Conv2D→Dense regressor **per chain**, sigmoid output of
width = number of predictable parameters, MSE loss. `scaling.py` is the only place that
applies per-row `StandardScaler`s; they're fit on train only and persisted, because
`crossimpl` must reproduce the exact same scaling. `inference.py` is the shared
load-model-and-predict path used by both training and the cross-impl study — keeping them
on one code path is what makes the comparison meaningful. Each chain writes to
`<results-root>/<chain_key>/`: `model.keras`, `feature_scalers.pkl`, `history.json`,
`metrics.json`, `predictions.csv`, `split_indices.npz`. Keras sessions are cleared
between chains to bound memory.

**POC II lives in the same packages** (folded in from `gefx.disent` on 2026-10-05; the
CLI group stays `gefx disent …`): `effects/drive_arms.py` (roster, `LoadedArm`) and
`effects/levels.py` (Rnonlin, `calibrate`); `data/grid.py` (levels, partition, the
per-arm sidecar, `validate_pairing`), `data/render_grid.py`, `data/dataset.FeatureStore`
(arms' caches memory-mapped, built on first read like POC I's, and fed to Keras as a
`PyDataset`); `training/architecture.py` (the POC I CNN *is* the encoder trunk:
`ArchitectureConfig` gained `time_pool` and `effect_dim`, and `ARCHITECTURES` is the
ladder), `training/encoder.py` (the trainer, `model.fit` like POC I),
`training/losses.py` (SupCon), `training/sampler.py` (P×K), `training/scaling.
PixelStandardizer` (POC I's per-row `StandardScaler`s already standardize per pixel;
this is the same computation streamed), `training/inference.open_run`;
`evaluation/retrieval.py` (the task, B0, B1, `embed`/`evaluate`), `probes.py`,
`between.py`, `loo.py`, `runner.py` (`compare`, `evaluate_runs`), `metrics.compare_runs`
(bootstrap) and `plots.py` (figures). `crossimpl/` was left as its own package.

**`evaluation/`** consumes only those per-chain files: `metrics.py` recomputes
per-parameter MAE/MSE with standard errors from `predictions.csv` rather than trusting
the aggregate in `metrics.json`; `plots.py` holds the shared primitives (`grouped_bars`,
`parity_grid`); `runner.py` drives a single run and `compare.py` sits one level above,
expecting `<results-base>/<FEATURE>/chain_metrics.csv`.

Note the nesting difference — `gefx train --results-root` writes chain dirs directly, so
a full sweep puts the feature name in the path (`results/second_main_run/Spec/distortion/`)
and `gefx cross-impl eval` resolves models as `<models-root>/<feature>/<effect>/`.

**`crossimpl/`** renders a *paired* evaluation set: the same audio segments and the same
normalized parameter vectors, rendered through several "arms" (implementations).
`pedalboard` is the mandatory in-domain reference arm — without it you cannot separate
"the model doesn't generalize" from "this eval set is just different".
`effects/registry.py` maps each reference parameter to a third-party plugin parameter
with a conversion function and an `exact` flag: exact mappings consume the *raw* physical
value (same unit), while non-exact ones (`onto(lo, hi)`, used where no physical
equivalence exists) consume the *normalized* value and are read via Spearman ρ rather
than MAE. Evaluation reports MAE, isotonic-calibrated MAE (an optimistic in-sample
ceiling on what monotonic calibration could buy), and ρ. Delay effects are deliberately
excluded — no third-party delay passed the sanity check.

Plugin quirks live in `effects/vst_adapter.py` and are worth preserving: the first
process call after `load_plugin` still uses stale parameters, so it is burned on silence
in `load_arm`; some plugins require stereo input (detected by the `ValueError` on a mono
probe).

## Conventions and gotchas

- **Datasets, results, plugins, `documents/` and `*.md` are gitignored**, except that
  `results/second_main_run/` and `results/teste_artigo/` were force-added and *are*
  tracked — they are the two reference results, and `cross-impl eval` defaults to the
  former's models. Anything else written under `results/` stays local. `documents/` is
  ignored wholesale, so the paper transcriptions and the `.tex` sources are local-only —
  read them from disk, don't expect them in git history. `CLAUDE.md` survives the `*.md`
  rule through an explicit `!CLAUDE.md` negation.
- **Commit messages: one short subject line** in Portuguese (`tipo(escopo): ...`), no
  body and no `Co-Authored-By` (user's rule). Ten commits of 2026-11-09…20 broke it and
  were reworded on 2026-12-01 (same trees); the `git_revision` in results written then
  still names the old SHAs. Old → new: 1c5e3c2 → c3e28fd, eb59233 → 7d9c88c,
  8cd7d6e → 6c7943d, c173928 → cf832d1, 35b645a → 6d96e32, 5ebc998 → 11ea119,
  bb0e9fb → 7b9da4a, fc6d840 → 1a60583, db7c5a4 → 1d1ca11, d6a0708 → 81d10ea.
- Feature caches live inside the dataset directory, so copying a dataset copies stale
  caches with it. `datasets/default` is ~98 GB, of which ~57 GB is cache (`Spec`
  alone is 41 GB).
- Caches are `<feature>.npy` for both POCs since 2026-10-05 (POC II opens them with
  `mmap_mode="r"`, because the arms' caches don't fit in RAM together). A `.npz` cache
  converts without re-extracting (`np.savez` doesn't compress):
  `unzip -p Spec.npz arr_0.npy > Spec.npy`. `datasets/disent_v2` and `disent_v2_entre`
  were converted on 2026-09-28; the POC I datasets (`default`, `cross_impl`,
  `other_dataset_structured`) on 2026-10-05.
- `datasets/other_dataset_structured` is the reference paper's data restructured into
  this repo's chain-key layout, and feeds `results/teste_artigo`. **It is not reproducible
  from code in this repo** — the script that produced it was never committed, and the raw
  download it came from has been deleted. Treat it as source data, not a derived artifact.

## POC II drive levels (`gefx.disent`)

The level of distortion `i` must sound the same in every implementation (arm) — that
equivalence is what the cross-arm retrieval tests. Two files:

- `experiments/disent_roster.yaml` — hand-edited: each arm's plugin, `drive_param`,
  `fixed` params, `stratum`, `sweep: [min, max]` (the knob range to scan; required for
  the pedalboard backend and for knobs that go to −inf).
- `experiments/disent_levels.yaml` — written only by `calibrate`, never by hand: per arm
  `levels` (what `render` uses) and `unmatched` (1-based levels the arm can't reach).
  `parse_roster` refuses levels that aren't strictly increasing or differ in count
  between arms.

```bash
gefx disent calibrate                       # ~3.5 min, 8 processes; rewrites the levels file
gefx disent render                          # uses `levels`; copies roster + levels into the dataset
```

How `calibrate` works (`gefx/effects/levels.py`): every arm's knob is swept and
scored with **Rnonlin** (Tan, Moore, Zacharov & Mattila, JAES 2004 — gammatone band
cross-correlation between dry and wet; 1 = clean). The reference (`pedalboard-tanh`)
spans `--ref-db 18.45 39` with levels **equally spaced in 1 − Rnonlin**, and each other
arm gets the knob matching each level's Rnonlin. Levels outside an arm's reach go to the
end of its knob and are flagged `unmatched`. Curves start at each arm's cleanest knob (at
very low gain BYOD-MXR gets *less* clean: noise, not drive).

Decisions already made — don't reopen without new evidence:

- **Levels are always the automatic Rnonlin matching.** Manual adjustment by ear (sliders
  and saving in `gefx disent tune`, and the Reaper JSFX) was dropped on 2026-09-27;
  `unmatched` levels are accepted as they come out. The read-only listening page that
  replaced it (`gefx disent tune`) was removed on 2026-10-05 too: it isn't part of the
  report. Don't bring manual levels back.
- **Crest-factor drop was tried and rejected**: it saturates at high drive and is fooled
  by filtering after the clipper (BYOD read as half-scale; boosting the input doesn't
  help). Spectral descriptors (centroid, flatness) and % clipped samples were also worse.
- Rnonlin was chosen because reference levels the user separated **by ear** had the most
  regular steps in 1 − Rnonlin (CV 0.15–0.18 vs 0.21 in dB). Sanity check: `lsp-tanh`
  (same curve and unit as the reference) lands within ~1 dB of it.
- **The gammatone bank is `scipy.signal.gammatone` in FIR form** (100 ms of taps) since
  2026-09-28, replacing our own Holdsworth implementation. The Rnonlin loop itself stays
  ours: there is no published code for it. Over the 8 arms × 8 stored levels × 8
  segments the new Rnonlin is within 0.0005 of the old one (the tolerance accepted for
  the Linux dm-Rat build was 0.001), and a full `calibrate` with it moved the knobs by
  ≤ 0.014 dB (BYOD-bigmuff level 1: 0.21 dB, on the flat part of its curve). So
  `experiments/disent_levels.yaml` and `datasets/disent_v2` were **kept**, not
  recalibrated or re-rendered. The pyfar `GammatoneBands` (Hohmann 2002) was also
  measured and rejected: up to 0.0016 off, plus heavy dependencies.
- 18.45 dB is the first audibly distorted level (guitar at −26 LUFS); 39 dB keeps
  `byod-bigmuff` (the weakest arm, Rnonlin floor 0.830) off its flat top — above that its
  top levels sounded identical. The weakest arm caps the range for everyone: a level some
  arm can't reach would leave a hole in the fully-crossed grid (`GridIndex` and
  `validate_pairing` require it).
- The reference is the anchor of the dB unit that the evaluation reports.
- **No tone factor** (dropped 2026-09-27). It was our own low-pass after the
  nonlinearity, meant as an exactly shared positive control, but each pedal's own EQ
  (in some, gain-dependent) made "tone level t" differ across arms. The grid is drive
  only (`d0`…`d7`, `config_index == drive_level`). Positive controls are same-arm
  retrieval (the diagonal) and `lsp-tanh`; content is an *invariance* check (a probe
  on `z_e` should stay near chance), not a positive control.
- **Content = 2 s segments, 5 per recording** (2026-09-27): all 400 Rossi recordings
  are 11.5 s, so 5 consecutive non-overlapping segments fit inside the 0.5 s edge
  margins. That is 2000 contents (`<recording>_s0`…`_s4`) with the same 2 s input, so
  the POC I regressor (B1, trained on 2 s Spec) stays comparable — longer segments were
  rejected for that reason and for the doubled input cost. The split is **by
  recording** (`source_audio_id`): all segments of a performance share a split, and
  `retrieve` refuses a query and catalog that share a recording. The segments measured
  well (median 5% of frames 30 dB below the peak, 3% without an attack), so no
  onset-based segment selection.

**Encoder loss: SupCon only** (2026-09-27, technique `supcon`). The user wants the
method to rest on published code, so they can review it against the original and write
less new code.

- `training/losses.py` is a line-by-line TensorFlow translation of `SupConLoss` from the official
  repo (HobbitLong/SupContrast, commit 72fd989, BSD-2), temperature 0.07, with the
  original's English comments; only `mask` and `contrast_mode='one'` are left out. Keep
  it a translation; don't "improve" it. `tests/training/test_losses.py` pins it to values the
  official PyTorch code gave on the same inputs (difference ~1e-7), so reviewing the
  translation is that test passing.
- The sampler is the P×K batch of Hermans et al. 2017 (P drive levels × K views); the
  retrieval search is `sklearn.neighbors.NearestNeighbors` (cosine, exact) since
  2026-09-28. Versus our old search, 8 of 25,600 picks changed on `supcon` seed 1
  (float32 near-ties): 68.18 → 68.17% drive exact. Runs evaluated before that date used
  the old search.
- Confidence intervals by recording: `scipy.stats.bootstrap(..., paired=True)` over
  per-recording means (valid because every recording has the same number of queries in
  the crossed grid). It reproduced RnC vs SupCon, +0.26 [−1.05; +1.57]; don't write our
  own grouped bootstrap again. It lives in `evaluation/metrics.py` (`compare_runs`), run as
  `gefx disent compare --a <run> ... --b <run> ...` (one pair per seed plus the seeds
  pooled per recording); it reproduces SupCon − regression on validation, +3.15
  [+1.17; +4.95] (old-loop runs, now in `removidos/validacao_laco_proprio/encoder/`, with
the patience-16 SupCon s3 in `validacao/teto/paciencia16/`).
- Migrating to PyTorch (+ pytorch-metric-learning, whose `SupConLoss` and
  `AccuracyCalculator` match ours numerically) was evaluated on 2026-09-28 and **not
  done**: it would cut ~200 lines but require re-running every POC II result and keeping
  two frameworks (TF stays for POC I and B1). `nmichlo/disent` doesn't fit at all
  (VAE-only frameworks, 64×64 encoders, no P×K sampler, and the DCI/MIG metrics we cut).
- The auxiliary drive regression (the old `contrastive_aux`) was **dropped**: our own
  code with no published reference, and not distinguishable from pure contrastive
  (44.0 vs 42.7% drive exact, +1.25 with by-content IC95 [−1.95; +4.41],
  `documents/poc2_estado_2026-09-07.md`, old 40-config grid).
- **Rank-N-Contrast was tried and removed** (Zha et al. 2023, kaiwenzha/Rank-N-Contrast,
  ported in commit 08b264f, removed after). Rationale for trying: drive is ordered and
  RnC puts that order into the distances of `z_e`. On `disent_v2` (one seed each, commit
  08b264f) it **tied** SupCon everywhere, with IC95 resampled by recording:
  - on the grid: 68.4 vs 68.2% drive exact, 0.89 vs 0.88 dB (diff +0.26 pt,
    [−1.05; +1.61]); errors ≥ 2 levels 1.5 vs 1.8%;
  - between levels (`gefx disent between`, queries at the 7 midpoints): right neighbour
    92.2 vs 91.7%, k-NN error 1.23 vs 1.22 dB (diff [−0.031; +0.038]). Both are below
    half a step (1.47 dB), and neighbours split ~44/48% between the two adjacent levels:
    **SupCon's `z_e` is already ordered**, because adjacent levels sound alike;
  - but RnC left twice the content readable by a linear probe (27.0 vs 13.3%).
  It also needed a temperature deviation (0.1 instead of 2, our `z_e` is unit-norm) and
  its repo has no license. Don't bring it back without new evidence.

**Two heads, `z_e` + `z_c`** (2026-10-17, branch `duas-cabecas`; the user put full
disentanglement back into the report; a pedal head was considered and dropped as
ill-posed: at the low levels the pedals sound alike). `ArchitectureConfig.content_dim`
adds `z_c` on the shared convolutions, with its own flatten branch (the 09-30 time-mean
ablation), trained with the same SupCon on `content_id`; loss = sum, equal weights.
Reference: Conditional Similarity Networks, "fixed disjoint masks" (Veit et al. 2017,
BSD-3 code), Lee et al. ICASSP 2020 for music. It needs `batch_by="content"`: the same
P×K of Hermans et al. with the trecho as class (P trechos × K = 8 levels), so every
level still appears P times; the default `level` draws exactly the same batches as
before (`batch_by` was called `config`, and `classes_per_batch`/`views_per_class`
were `configs_per_batch`/`views_per_config`, until 2026-10-31; old manifests keep the
old names, nothing reads them). `poc2` (one head) stays the report's encoder; the rungs are `poc2` →
`--batch-by content` → `+ --content-dim 32`. `gefx disent probe` also probes `z_c`
(column `code`). `gefx disent independence` measures how independent the codes
are (2026-11-12, after the advisor suggested an HSIC independence loss): normalized HSIC
= CKA (`evaluation/independence.py`, a translation of Kornblith et al.'s official
notebook, RBF with the median bandwidth) for `z_e`×`z_c`, `z_e`×trecho, `z_e`×pedal and
`z_c`×trecho, within each level and overall, with a permutation null. On the two-head
runs: `z_e`×`z_c` 0.027–0.032 within level (null ~0.006; untrained 0.37). **This RBF
measure is insensitive** to what the probes and neighbours see: `z_e`×trecho moves only
0.153 (untrained) → 0.100, and stays at ~0.095 when the content left in `z_e` halves
(below). Report it next to the probes, never alone.

**HSIC as a loss: a generic regularizer, not independence** (branch `hsic`, 2026-11-14/15;
the user asked to try it anyway; reviewed by a Fable instance). `--hsic-content λ` (CKA
`z_e`×`z_c`), `--hsic-arm λ` (CKA `z_e`×pedal label) and its control
`--hsic-shuffle-arm` (the same term on a fixed random relabeling), `training/hsic.py` =
the same biased CKA in TF (bandwidth under `stop_gradient`), added to the two-head
SupCon; `scripts/poc2_hsic.sh`, `validacao/hsic/`. λ ∈ {1, 10} chosen on seed 1 by the
probes, then λ = 10 over 3 seeds. 3-seed means, base / +`z_e`×`z_c` / +pedal /
+shuffled pedal (validation; content chance is **1%** here, 100 trechos — the 0.25%
elsewhere is the test catalog):
- linear probes in `z_e`, within level: pedal 43.3 / 29.1 / 22.2 / 23.4 (chance 12.5),
  content 24.7 / 7.8 / 6.5 / 6.6, drive 73.9 / 73.6 / 72.8 / 72.1;
- non-linear (`scratchpad`, not committed): k-NN pedal 26.5 / 19.2 / 15.1 / 16.2,
  k-NN content 13.7 / 6.3 / 5.5 / 5.9; same trecho as nearest neighbour in another pedal
  25.3 / 12.2 / 9.9 / 10.0 (untrained 68); within-level effective rank 2.55 / 1.95 /
  1.98 / 1.96;
- retrieval: 1-NN 65.1 / 64.8 / 64.5 / 63.8, prototype 73.7 / 73.6 / 74.6 / 73.4 — no
  detectable change (inside the ±2.5 pt rerun noise).
**The shuffled-label control reproduces the whole effect**, so the pedal term does not
work through independence from the pedal: CKA against any batch partition compresses
`z_e` within the level (rank 2.55 → ~1.96), which takes pedal and content out together
(the `z_e`×`z_c` term cuts the pedal as much as its own target). The content does fall
non-linearly too (neighbours 25 → 10%), so "hidden from a linear readout" was wrong.
Also wrong, and removed: "a content batch can't see within-level content" — the loss
sees content shared across one trecho's levels. Per-pedal centering (`center_by_arm`)
does **not** reach the old 14.3% on these runs (pedal probe 57 / 35 / 26%). Report it,
if at all, as an exploratory regularizer, not as disentanglement. Pedal λ = 1 (seed 1
only) gave 68.0 / 75.2 but cleaned less (pedal 40%); not rerun.
**Test pass of the λ = 10 runs** (2026-11-30, at the user's request so the report has
no validation exception; HSIC block of `scripts/poc2_teste.sh`, log
`results/disent/v2/teste_2026-11-30_hsic.log`; nothing retrained, λ still chosen on
validation). Base (`duas_cabecas/conteudo`) / +`z_e`×`z_c` / +pedal / +shuffled pedal:
probes pedal 50.8 / 38.8 / 32.5 / 33.1, content 13.7 / 3.0 / 2.3 / 2.4 (chance 0.25%),
drive 78.1 / 76.9 / 76.7 / 76.1; mean code 75.2 / 74.6 / 74.6 / 73.5; 1-NN 67.7 / 66.0 /
66.5 / 65.3, by-recording IC95 vs base −1.67 [−2.29; −1.01], −1.19 [−1.86; −0.51],
−2.32 [−2.99; −1.64] (7 of 9 seed pairs lower, within the ±2.5 rerun noise). Same
conclusion: the shuffled control reproduces the effect.

**What `z_e` contains** (2026-09-27, `supcon` seed 1, catalog split; analysis run by
hand, numbers to be regenerated by `probe` and `loo`):

- 93% of `z_e`'s variance is between drive levels: drive dominates the geometry.
- **The pedal is a constant offset per pedal**, not missing invariance in general. The
  global arm probe *rose* after training (43% untrained → 56%), but the within-level
  variance due to the pedal *fell* 3.6× (0.0148 → 0.0041): what's left is small but
  clean. Subtracting each pedal's mean `z_e` (no labels) takes the arm probe to 14.3%
  (chance 12.5%) and raises cross-arm retrieval 68.2 → 70.5% (same-arm control 71.1%).
  Why it's there: Rnonlin equalizes the *amount* of distortion, not the *character*
  (EQ, harmonic signature, BYOD's post-clip filter, Rat's filter; Rnonlin ignores
  linear filtering by design), and SupCon has no term against a residual that doesn't
  hurt level separation. The probe identifies bigmuff/mxr/Rat/hardclip at ~95% and
  confuses the three smooth waveshapers (tanh, pedalboard-tanh, sine); retrieval
  neighbours follow the same families (bigmuff → mxr 62%).
- `retrieval.center_by_arm` does that centering (per-channel mean normalization, as in
  speech). `loo` reports each condition with and without it (`centrado`); it assumes
  the pedal's unlabeled samples cover the levels evenly.
- **Content is reduced, not removed.** The global content probe (81% → 13%) overstated
  it: level dominates `z_e` and content's direction changes with the level. Within one
  level, content still reads at 51–55% (untrained 74–76%, chance 0.25%), and the nearest
  neighbour in another pedal at the same level is the same segment 36–39% of the time
  (untrained 67–71%). Within a level, content is 66% of `z_e`'s variance. Retrieval
  doesn't suffer (query and catalog share no recordings). Hence `linear_probes` now
  probes the nuisance factors **within each drive level** (`within="drive_level"`).
- Don't bring back the GRL for the pedal: in the old study it didn't remove it.
- Regenerated by `gefx disent probe` (within-level, 3 seeds): arm 60.8–65.6% (untrained
  46.2%), content 40.9–47.9% (untrained 74.6%), drive 73.8–77.9% (untrained 40.7%).

**Encoder and protocol (2026-10-01, branch `escada-poc1`).** The step from POC I to
POC II must be deliberate: every difference from the POC I CNN has its own measured
rung or a written reason. The encoder (`ARCHITECTURES["poc2"]`, the
`EncoderTrainConfig` default) is the POC I CNN (`ARCHITECTURES["poc1"]`, which is
`experiments/base.yaml`'s `ArchitectureConfig`) plus two rungs: the time mean and
filters (32, 64), still two conv blocks as in POC I. **The four-block trunk (32, 64,
96, 128) was dropped on 2026-10-07** (user's decision: not significant), now the rung
`poc2_fundo`: under the current protocol (validation, 3 seeds, 20k) it gave +1.12
[−0.87; +3.31] over the two-block encoder (seeds −1.1/+3.5/+0.9). Its only case was
lower nuisance in `z_e` (probes pedal 32–34 vs 36–48%, content 14–15 vs 18–24%).
Old-protocol numbers, each rung measured with SupCon over 3 seeds at 4,000 steps
(cross-arm drive exact; `results/disent/v2/escada/`):

- POC I CNN + regression 49.9% → + SupCon 51.9% → **+ time mean 60.5% (+8.6, every
  seed +7.6..+9.3; it also helps regression)** → + filters (32, 64) 63.7% → + four
  blocks (32, 64, 96, 128) 65.2%. Swapping POC I's two Dense(64) for one Dense(256)
  (the previous encoder, `results/disent/v2/encoder/`) gave +1.5 but more than doubled
  the content readable in `z_e` (19% → 44%), so the two Dense(64) stay.
- With regression the bigger trunk doesn't help (48.2 vs 49.9%); SupCon gains +2 on
  the POC I CNN and +18.5 on the bigger trunk.
- Without the time mean (flatten) the previous encoder lost 3.1 pt, IC95 [+2.2; +4.0].
- 16,000-step curves (1 seed) flatten after ~10k; at 16k the chosen encoder reached
  70.5% with content 7% / pedal 50% in the probes, the Dense(256) one 72.9% / 24% / 63%.
- The ladder (`escada/`) and the time-mean ablation (`ablacao_tempo/`) predate the
  validation split, the cosine and best-checkpoint selection, so HEAD can't reproduce
  them whatever the options; check out 501e018 / 617ea20 for that. Their exclusive
  options (`time_pool="max"`, the fixed rate `lr_schedule="constant"`, `--time-pool`)
  were removed. HEAD also no longer loads their runs (nor the old `encoder/` ones):
  the defaults for manifests without `time_pool`/`trunk_layers` and for LOO summaries
  without `centrado` were removed on 2026-10-05.
- **The ladder is rerun under the current protocol** (decided 2026-10-05, so the
  encoder choices no longer rest on the test split): every rung is a named
  architecture (`ARCHITECTURES`, in order, each one field away from the previous:
  `poc1`, `poc1_media`, `poc2`, `poc2_fundo`; `--arch`), and
  `scripts/poc2_escada.sh` trains them over 3 seeds into
  `results/disent/v2/validacao/escada/<rung>/` (`poc2` is `validacao/encoder/`).
  Results (2026-10-06, SupCon val drive exact): poc1 50.3 (regression 47.6) →
  poc1_media 62.4 (regression 60.4) → poc2 66.5 → poc2_fundo 67.7. When the four
  blocks were dropped, the two-block SupCon runs (then the rung `poc1_media_largo`)
  became `validacao/encoder/supcon*`, the four-block SupCon/regression runs became
  `escada/poc2_fundo/`, and the four-block controls, LOO and diversity went to
  `removidos/encoder_quatro_blocos/`; the controls, regression, LOO (2 seeds) and
  diversity (2 seeds) are rerun on the two-block encoder.

Protocol: up to 20,000 steps with the learning rate on a cosine from 1e-3 to 1e-6 over the
budget (`--cosine` of the official SupContrast, `lr * 0.1 ** 3`; Keras `CosineDecay`),
validation error (the test's cross-arm search, in dB) every 500 steps, keep the
minimum's weights (Goodfellow et al. 2016, alg. 7.1). **No early stopping** since
2026-10-05 (the `patience` option was removed afterwards): with patience 16 (Prechelt 1998) the cosine was cut before
it annealed (SupCon seed 3 stopped at 17,500 with its best at 9,500; the 40k test
likewise), and the official SupContrast trains the whole budget. The cosine and
a longer patience came after the first validation runs: at POC I's fixed rate the
validation curve jittered 0.08 dB (SupCon) / 0.32 dB (regression) between evaluations,
so the minimum was an isolated dip (seed 1 stopped while the moving average still fell)
and the regression's best-checkpoint number was optimistic (selection bias, Cawley &
Talbot 2010). A moving average of the metric was considered and dropped: no published
reference.
The cap was chosen on 2026-10-05 (val, `results/disent/v2/validacao/teto/`): 40k (1 seed)
was no better for SupCon, and with patience 16 it stopped before the cosine annealed.
10k was adopted for a few hours and reverted: it cost the regression −2.75 pt
[−4.10; −1.48] (every seed lower; its direct readout −2.1) and SupCon ~1 pt (69.4 vs
68.3%, 6 runs each, Welch p = 0.15). The reported baselines must not be shortchanged
by the budget, so 20k stays. **The by-recording bootstrap CI does not include training
variance**: two identical 3-seed batches of SupCon at 10k differed by −1.45 pt
[−2.54; −0.31], and same-seed reruns differ by up to ±2.5 pt (GPU nondeterminism).
Never decide on one seed, and read a by-recording CI as a lower bound on the
uncertainty; compare at the seed level (or more seeds) when the gap is ~1–2 pt. The
model is compiled with XLA (`jit_compile`, off under `--deterministic`, which lacks a
deterministic XLA MaxPool gradient — the `--sem-xla` flag used for the check was
removed) and the next batch is read in a thread: 59 → 13 min per SupCon run at 10k.
**Since 2026-10-05 the trainer is Keras `model.fit`** (a `PyDataset` of P×K batches drawn
in order beforehand, an epoch per `eval_every` steps, the validation search in a
callback and `EarlyStopping(restore_best_weights=True)` with no patience; `bn_only` is
the same fit at rate 0), replacing our own loop. Every POC II run before that came from
the old loop, and HEAD can't load them (the manifest now stores `architecture` +
`input_shape`), so the validation round, LOO, diversity and the ladder are to be rerun
(`scripts/poc2_validacao.sh`, which now also runs `loo` and `diversity`, then
`scripts/poc2_escada.sh`). The old loop's validation round, LOO and diversity were
moved to `results/disent/v2/removidos/validacao_laco_proprio/` before the rerun
(launched 2026-10-05); `validacao/teto/` stayed in place. The new evaluation path reproduced the old SupCon and B1
validation metrics exactly (the regression's direct readout within 1e-7). XLA vs no XLA over
3 seeds at 20k: −0.10 pt [−1.57; +1.24]; regression matched too. Mixed precision
(36 vs 68 ms/step on the GPU) was not adopted: the memmap read (~54 ms/batch) would
dominate. Dropping conv blocks only saves 15–25%.
Validation = 2 × 20 of the 240 train recordings (`val_query`, `val_catalog`), carved at
load time by `grid.validation_recordings`, so the sidecar and the test split are
unchanged. **During development only the validation is read** (user's rule,
2026-10-01): `train`, `retrieve`, `probe` (it probes the split's catalog), `loo`, `diversity` and
`plots` default to it and write `*_validacao.*` (names from `grid.split_file`). The test is read once, at the end, with
the final models: `scripts/poc2_teste.sh` (`gefx disent evaluate --split teste`, the
`--split teste` flags, `between`, which only exists on test recordings). Defaults write
to `results/disent/v2/validacao/` (`scripts/poc2_validacao.sh`). Everything under `results/disent/v2/encoder/` and
`escada/` used the old protocol (fixed steps, intermediate evaluations on the test, last
step kept — which sometimes collapsed, e.g. 52–55% → 42% at the final step), and the
ladder choices were made on the test split.

Not yet written anywhere else: the B1 regressor was trained on segments of all 400
recordings (POC I split by row), including the POC II query recordings — it favours B1
(kept as is on 2026-10-31: no POC I retraining; the report must say it next to B1);
and the chorus was dropped from the POC II scope without a written reason.

**Results on `disent_v2`** (2026-09-27, commits 08b264f–8ff0d06; `results/disent/v2/`,
old encoder and protocol):

- Ladder: `supcon` 66.7% drive exact, 0.95 dB (3 seeds: 68.2 / 64.0 / 68.0) vs B1 48.9%,
  B0 32.4%, untrained 31.8%, chance 12.5%. Midpoints between levels: right neighbour
  ~91%, k-NN error ~1.22 dB (< half a step, 1.47 dB) in all 3 seeds.
- Leave-one-arm-out (1 seed; seen → unseen): lsp-sine −0.2, pb-tanh −1.4, lsp-tanh −1.7,
  lsp-arctan −4.6, dm-rat −12.9, byod-mxr −23.6, byod-bigmuff −37.7, lsp-hardclip
  −39.9 points (mean −15.2). Transfer depends on whether a pedal of **similar character**
  is in training, not on the plugin family (hardclip is LSP) nor on the stratum. No
  unseen pedal falls to chance (worst 29%). Old study's small costs (−5.8 hardclip, −9.1
  bigmuff) were floor effects: those arms were at 40% / 23% even when seen.
- Per-pedal centering in LOO: unseen mean 53.0 → 55.2% (bigmuff 31.8 → 41.2, others
  within ±3). It fixes the offset, not the missing character.
- Diversity curve (byod-mxr held out, 1 seed): 20–29% with 1–5 waveshapers in training,
  then **+12.5 when byod-bigmuff (the other BYOD) enters** (38.1%) and 42.8% with the Rat.
  Contradicts the old "flat curve"; a second seed would confirm it.
- Framing: Koo et al. 2023 (FXencoder, contrastive encoder that keeps only the effects)
  for audio; Wang et al. §3.3.2 (grouped supervision, ML-VAE/DC-IGN) for DRL. The
  time-average in the encoder is the "sequence-level factor" bias of FHVAE (Hsu et al.
  2017/2018).
- **FHVAE was evaluated and rejected as a base**: its code is TF 1.0/Python 2.7/Kaldi
  (unusable here, ScalableFHVAE likewise and unlicensed); it is an unsupervised VAE
  (a decoder = more code); and its sequence-level latent would take drive, arm and guitar
  timbre together, since all are constant in time. DSVAE has the same objection.

**Review fixes (2026-10-31, branch `revisao-2026-10`).** What changed and what is stale:

- **Same-arm control** (`same_arm_control`, `same_arm_drive_exact`) is now the real
  diagonal: the catalog holds only the query's arm (`retrieve_by_arm(...,
  catalog_arms="mesmo")`). Before, it searched every arm, the query's included. Every
  validation run was re-evaluated with it (cross-arm numbers unchanged to 0.03 pt):
  SupCon `validacao/encoder` 68.6 / 65.8 / 70.6% (was 69.0 / 64.9 / 69.6%), so crossing
  implementations costs ~1.8 pt on validation, not ~1.3. Test-split numbers in the
  report predate the fix and must come from the final `scripts/poc2_teste.sh` pass.
- **B1 and the direct readout** answer the ladder step in dB too, like the search (the
  continuous output is `raw_drive_db`): B1 validation 2.07 dB, was 2.49.
- **LOO standardizer**: the cache key was `file_name` only, identical across arms, so
  every 7-arm slice in one `gefx disent loo` process reused the first one's
  standardizer, held-out arm included (all 16 `loo/*/standardizer.npz` were equal; the
  k=7 point of the diversity curve reuses `loo/byod-mxr`). The key is now (arm, file).
  Retrained on 2026-10-31/11-01 (2 seeds; the old runs are in
  `removidos/loo_padronizador_errado/`; now 8 distinct standardizers, one per held-out
  arm). Seed-paired cost, new (old): lsp-tanh +1.9 (+0.2), pedalboard-tanh −4.6 (−5.1),
  lsp-arctan −2.0 (−5.1), lsp-sine +2.6 (−1.4), lsp-hardclip −34.3 (−35.0),
  byod-bigmuff −31.1 (−29.3), byod-mxr −28.4 (−32.8), dm-rat −15.3 (−13.4); mean
  −13.9 (−15.2); by stratum S1 −1.3, S2 −11.2, S3 −24.9. Same picture: smooth
  waveshapers transfer, hardclip and the pedals don't. Per-pedal centering now barely
  helps (mxr 36.2 → 38.4, bigmuff 34.5 → 34.9). Diversity curve (byod-mxr held out),
  k = 1…7: seed 1 25.1 24.0 25.4 28.4 30.9 36.5 40.9, seed 2 24.5 22.8 27.5 26.2 29.4
  38.1 31.6 (k=7 was 31.4 / 32.5). The jump enters at k=6 (byod-bigmuff); k=7 (+ Rat)
  differs by 9 pt between seeds, so it carries no conclusion.
- **Transfer cost** pairs each LOO seed with the same seed of the all-arms encoder
  (`supcon`, `supcon_s2`); it compared the 2-seed LOO mean with seed 1 alone. On the
  old LOO runs: mean cost −15.2 pt (was −17.0), lsp-tanh +0.2 (was −2.5). The diversity
  figure's "seen" line pairs seeds the same way.
- **Calibration segments** now come from training recordings only (not validation),
  with the render's 0.5 s margins; before, `paths[-8:]` included 2 test (`query`) and 2
  validation recordings and no margin. `experiments/disent_levels.yaml` and
  `datasets/disent_v2` were **kept**: recalibrating with the new segments moved the
  knobs by ≤ 0.35 dB (byod-bigmuff ≤ 0.94, byod-mxr level 1 −2.4 dB), less than merely
  changing the segment seed with the new code (up to 2.7 dB, byod-mxr level 1; dm-Rat
  1.5) — the stored levels are within the calibration's own sampling noise. So
  `calibrate` no longer reproduces the stored levels file byte for byte, and
  recalibrating means re-rendering `disent_v2` and retraining everything.
- **cross-impl registry**: the LSP distortion arm now fixes the same clipper parameters
  as `lsp-tanh` (sigmoid threshold −12 dB; the plugin default −3 dB saturated far later
  than pedalboard: THD 0.009 vs 0.055 at 25 dB, now 0.046), and the flanger's
  `centre_delay_ms → min_depth_ms` is non-exact (not the same quantity). The flanger's
  `feedback_gain_db` caps at −1 dB (feedback > 0.891, ~4% of draws, saturates).
  `datasets/cross_impl` was rendered before this; re-render it before quoting
  distortion/flanger cross-impl numbers again.

**Proposal-coherence review (2026-11-09, branch `revisao-2026-11`).** The proposal's
question was whether a disentangled latent beats POC I *and* simply training with more
implementations. Validation, 3 seeds, commit c3e28fd:

- **Two readings of the same code.** `prototype` (`retrieval.prototypes`,
  `retrieve_by_arm(by_prototype=True)`): one catalog item per (arm, level), the mean
  code of its renders — the proposal's own catalog, and the report's main reading.
  The 1-NN over individual renders stays as the second reading (and still selects the
  checkpoint: no retraining). SupCon: 1-NN 66.5% / 0.96 dB → prototype 75.6 / 72.8 /
  77.7% (75.4), 0.70 dB. The ~9 pt are content left in `z_e` deciding between
  neighbouring levels.
- **SupCon ties the regression** trained on the same data: regression direct readout
  75.2 / 72.5 / 76.7% (74.8), 0.70 dB; by prototype 75.0%. Same at every ladder rung
  (SupCon prototype / regression direct): poc1 60.8 / 61.1, poc1_media 71.6 / 71.8,
  poc2 75.4 / 74.8, poc2_fundo 78.4 / 77.6. So the gain over B1 (49.8%) is multi-arm
  training on Rnonlin-paired levels, not the contrastive loss; the answer to the
  proposal's second question is no (seen arms). SupCon leads only in the 1-NN reading
  (+2.3). The report and poster say so.
- **Single-arm catalogs** (`retrieve_pairs`, `metrics["pairs"]`/`pair_summary`): the
  proposal's use case, and the same-size control. SupCon prototype: other arm 74.8%,
  own arm 75.9% (crossing costs ~1 pt), worst pair 64–71%; 1-NN 64.8 vs 68.4 (3.6 pt —
  the pooled-catalog "1.8 pt" compared a 7× larger catalog with the diagonal).
  Untrained: 30.8 vs 44.5.
- **LOO by prototype** (2 seeds, seed-paired): lsp-tanh +1.3, lsp-sine +0.5,
  pedalboard-tanh −2.6, lsp-arctan −3.2, dm-rat −20.2, byod-mxr −37.3, byod-bigmuff
  −40.2, lsp-hardclip −41.4; mean −17.9 (1-NN −13.9). The prototype buys nothing on a
  dissimilar unseen arm (33–37% in both readings): that error is systematic.
  Diversity curve by prototype, k = 1…7: seed 1 25.6 26.1 23.1 25.1 23.5 42.8 43.2,
  seed 2 31.5 29.6 27.1 24.1 25.9 42.0 28.7.
- **Condition (2) of the proposal** = `gefx disent loo --technique regressao`
  (`validacao/encoder/loo_regressao/`, `custo_*_direta` columns; 2 seeds, finished
  2026-11-10). **The regression transfers as well as SupCon**: unseen arm, direct
  readout (SupCon by prototype): lsp-tanh 72.6 (75.2), lsp-sine 70.3 (74.0),
  pedalboard-tanh 72.3 (72.8), lsp-arctan 74.6 (72.3), dm-rat 50.1 (47.9), byod-mxr
  36.1 (36.0), byod-bigmuff 37.8 (36.8), lsp-hardclip 37.6 (35.4); mean 56.4 (56.3),
  cost −17.4 (−17.9), 1.46 dB (1.47). So the answer to the proposal's second question
  is no for unseen arms too. Per-arm centering + prototype helps the regression's 1-D
  code and not `z_e`: mxr 36 → 60.5, hardclip 38 → 55.3, bigmuff 38 → 45.8 (both
  seeds; unseen mean 62.8 vs SupCon 56.8) — much of the scalar's error on an unseen
  pedal is a constant offset; transductive, so not comparable to the other columns.
- **`poc2_fundo` stays out** (user, 2026-11-10): by prototype it is +3.0 pt in all
  three seeds (+3.0 / +4.8 / +1.4; by 1-NN it was +1.12, not significant), but the
  regression gains the same, so the tie doesn't change, and adopting it means redoing
  controls, LOO and two heads. Don't reopen.
- **Listening check**: the user checked the cross-arm equivalence of the `disent_v2`
  levels by ear, informally, and was satisfied; no blind test. The report says so.
- **The test pass was run** on 2026-11-19/20 (commit 81d10ea; logs
  `results/disent/v2/teste_2026-11-*.log`), and the report and poster numbers were
  switched to it on 2026-11-21; nothing about the models or the protocol changes after
  this. It confirmed validation (SupCon prototype 75.1%, regression direct 75.8%, B1
  48.9%; LOO mean cost −19.2 / −19.7), except that the 1-NN lead of SupCon over the
  regression vanished (−0.14 [−0.95; +0.68]). On test, `independence` runs with
  `--within-only`: the whole-catalog row builds 25,600² Gram matrices and ran the
  machine (15 GB) out of memory; run long jobs with `systemd-run --user`.

**Adding a pedal**: find its drive parameter with `gefx inspect-plugin <vst3>`, add it to
the roster with a `sweep`, run `calibrate` (into a scratch `--levels`/`--curves` first:
it rewrites every arm's knobs, see the review fixes above). It fits if its Rnonlin
reaches ≥ 0.989 at the low end and ≤ 0.846 at the high end (the stored levels; with the
current train-only segments the printed range is 0.989–0.841); otherwise it gets
`unmatched` levels. Then either accept them, drop the pedal, or lower `--ref-db` MAX —
which changes every arm's levels, so do it deliberately.

Pedals evaluated on 2026-09-27:

- Added: `dm-rat` (knob `distortion`, `filter` at 0 = open, like the hardware) reaches
  0.998–0.721.
- Left out: ChowCentaur only reaches 0.930 (to be evaluated later at the levels it
  reaches, not as a training arm); TAL-Bitcrusher is not a drive (`sample_rate` is
  non-monotonic and inverted, `compand` stops at 0.931); TSE 808 is VST2-only, which
  pedalboard can't load.
- Dropped: VZtec Fuzz (Face voice, `gain` 50, knob `input_level`). Its cleanest point is
  0.9821 whatever the gain or voice, so level 1 was `unmatched`; fitting it would need
  `--ref-db` MIN ≥ 20.64 dB (≈21 dB off its flat top), which moves every arm's levels.
  It is also slightly stateful across calls despite `reset=True`.
- Plugin robustness kept from the Fuzz: the first instance of a plugin in a process can
  come out NaN from sample 8192 of every call (the Fuzz did in ~half of the processes;
  not concurrency or timing — an earlier "two instances at once" diagnosis was wrong).
  `load_arm`'s probe catches it and loads another instance, keeping the broken one alive
  in `_BROKEN` (freeing it first doesn't help). `LoadedArm.render` also raises on
  non-finite output instead of writing it.

State as of 2026-09-27: 8 arms calibrated (the 7 original + `dm-rat`, dm-Rat v0.1.2,
github.com/davemollen/dm-Rat). It was calibrated with its Windows build; on Linux the
build exposes the same parameters and hits the targets within 0.001.

The repo's `.git/config` has `core.autocrlf=false` and `core.filemode=false`, set for the
Windows side of the dual boot (no longer used); unset them if they get in the way.
