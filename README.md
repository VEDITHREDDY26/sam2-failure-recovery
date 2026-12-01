# Detecting and Recovering from Tracking Failures in SAM 2

**An oracle-guided analysis of training-free failure recovery for video object segmentation**

Shreshta Reddy Saireddy · Vedith Reddy Kommula — CAP 5415 Computer Vision, University of Central Florida, Fall 2026

SAM 2 is the state of the art in semi-supervised video object segmentation, but it still loses the
target under occlusion, distractors and fast motion, and often does not recover. This repository
contains a complete, training-free wrapper around an **unmodified SAM 2.1** (Hiera-Tiny and
Hiera-Large) that

1. **detects** tracking failures online, using only SAM 2's own per-frame outputs (object score,
   change in mask area, jump of the mask centre, abrupt disappearance), and
2. **recovers** by re-prompting SAM 2 at the flagged frame with a box from a CSRT tracker that is kept
   aligned with SAM 2's last reliable mask, then re-propagating the following frames,

together with the full evaluation behind our report: a classical CSRT + GrabCut baseline, an oracle
study that isolates the detector from the re-prompt box, two recovery extensions, and analyses of
failure types, speed and where recovery helps. Every number we report is backed by a per-video CSV in
`results/` and can be regenerated from the commands below.

## Contents

- [Overview](#overview)
- [Headline results](#headline-results)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start-mac-or-linux-cpu-no-datasets-needed)
- [Setup](#setup)
- [Reproduce](#reproduce)
- [Detailed results](#detailed-results)
- [Team and credits](#team-and-credits)

## Overview

```mermaid
flowchart LR
    A["Frame t"] --> B["SAM 2.1 video predictor<br/>(unmodified)"]
    B --> C["Mask and object score"]
    C --> D{"Failure detector<br/>4 rules on t and t-1"}
    D -- "no flag" --> E["Re-initialise CSRT<br/>on the reliable mask"]
    D -- "flag" --> F["Aligned CSRT box<br/>+ box sanity check"]
    F -- "valid box" --> G["Re-prompt SAM 2 at t,<br/>replay earlier frames,<br/>resume from t"]
    G --> B
```

| | |
|---|---|
| **Task** | Semi-supervised VOS from a first-frame box prompt |
| **Model** | SAM 2.1 Hiera-Tiny and Hiera-Large, official weights, used as a library |
| **Data** | DAVIS 2017 val (30 videos, 61 objects); SA-V val (155 videos, tuning only); a seeded 60-video SA-V test subset (105 objects) |
| **Metrics** | J, F, J&F from the official DAVIS and SA-V evaluators; FPS; detector precision, recall, PR-AUC; paired bootstrap intervals and per-video better / worse / same counts |
| **Protocol** | Every threshold and model choice is tuned on SA-V val and frozen (git tags) before any test run; ground truth is never read at inference; oracle runs are named `oracle` everywhere |
| **Experiments** | E1-E13: baseline, full system, rule ablation, threshold sweep, learned detector, model size, oracle study, tracker variants, timing, qualitative results and failure types, verified recovery, where recovery helps, a stronger re-prompt box |

## Headline results

J&F (%) with 95% bootstrap intervals over videos; the change is the paired difference to SAM 2
alone, in points (`results/main_table.csv`).

| Method | DAVIS 2017 val | change | SA-V test subset | change |
|---|---|---|---|---|
| CSRT + GrabCut (classical baseline) | 34.8 [30.1, 39.7] | | 25.5 [21.1, 29.7] | |
| SAM 2.1 Tiny | 83.9 [77.1, 89.7] | | 70.6 [65.1, 75.8] | |
| SAM 2.1 Tiny + our recovery | 82.9 [75.5, 89.4] | -1.1 [-3.1, +0.5] | 66.7 [61.1, 71.9] | -3.9 [-8.6, +0.6] |
| SAM 2.1 Large | 87.0 [80.3, 92.6] | | 76.7 [71.5, 81.2] | |
| SAM 2.1 Large + our recovery | 86.5 [80.1, 91.9] | -0.5 [-1.6, +0.5] | 69.5 [63.6, 75.1] | -7.2 [-11.5, -3.2] |

**Key findings**

- **SAM 2 is far ahead of the classical baseline** (+45 to +52 J&F points), yet it still fails
  on 26.0% (Tiny) and 19.4% (Large) of annotated SA-V test frames (`results/failure_stats.csv`).
- **Training-free recovery, as designed, does not beat SAM 2 alone.** It lowers J&F in all four
  model and test-set cells; only the Large SA-V loss is significant, and every worse case is reported.
- **The re-prompt box is the main bottleneck (oracle study, Tiny).** On SA-V test, a ground-truth box
  turns the change from -3.9 into +3.5 points, ground-truth failure flags only into -1.0, and both
  together into +8.2 (`results/e7.csv`): re-prompting can help, but only with a correct box.
- **SAM 2's own signals are weak failure detectors.** No threshold setting reaches precision above
  0.40 on SA-V val (`results/e4.csv`), and a learned logistic regression on the same signals does not
  change the picture (`results/e5.csv`). Most re-prompts are false alarms on objects SAM 2 was still
  tracking (62% for Tiny on SA-V val, `results/e12_false_alarms.csv`).
- **Simple fixes do not close the gap.** A verification step finds no safe re-prompt to accept (E11),
  and a confidence-gated ViT tracker removes most of the damage (+6.6 points over the CSRT recovery for
  Large on SA-V test) but does not beat SAM 2 alone (E13, `results/e13.csv`).

Our numbers use a first-frame **box** prompt for every method, so they are comparable with each
other but not with leaderboard results, which prompt with the first-frame mask.

## Repository structure

```
src/common/      config loader, mask PNG I/O, boxes, per-frame signal schema
src/data/        DAVIS and SA-V loaders, first-frame boxes, seeded SA-V test subset
src/baseline/    CSRT + GrabCut baseline
src/sam2_runner/ SAM 2 wrapper, per-frame signals, caching, timing
src/detection/   failure labels, rule detector, learned detector, streaming adapter
src/oracle/      ground-truth flags and boxes (oracle runs only, named "oracle")
src/recovery/    aligned CSRT, box check, recovery module, online runner
src/eval/        official-scorer wrappers, completeness checks, bootstrap, main table
experiments/     one package per experiment: e1 ... e13 (e10_overlays and e10_types for E10,
                 verify/ for E11), sam2_runs/ (SAM 2 alone), tune_rules/ (rule tuning),
                 spikes/ (early feasibility check of re-prompting, not used for any result)
configs/         YAML / JSON settings; configs/detector/ and configs/verify/ are the frozen ones
scripts/         checkpoint download, demo video
notebooks/       optional Colab notebooks (all reported GPU runs used Slurm jobs, see GPU below)
tests/           pytest suite (862 tests) with a tiny synthetic video (tests/fixtures/)
results/         per-video and summary CSVs behind every number we report
figures/         generated figures
```

Every module, class and function is documented, and `ruff` enforces docstrings on new code.

## Quick start (Mac or Linux, CPU, no datasets needed)

These commands install the CPU dependencies, run the test suite on a tiny synthetic video and
rebuild the main results table from the committed per-video CSVs (the output is byte-identical to
`results/main_table.csv`):

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python -m src.eval.tables --csv-out /tmp/main_table.csv --tex-out /tmp/main_table.tex
cmp /tmp/main_table.csv results/main_table.csv && echo identical
```

Re-running SAM 2 and the recovery experiments needs the datasets and a GPU; see Setup and Reproduce.

## Setup

### Mac (CPU: tests, tables, figures)

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

`requirements.txt` pins the runtime and development packages (NumPy, opencv-contrib, pandas,
scikit-learn, matplotlib, PyYAML, scikit-image, scipy, pytest, ruff, black, mypy). The tests run
on a synthetic fixture and need no data and no GPU. Everything that reads only the CSVs in
`results/` (all tables and figures) runs on the Mac.

### GPU (SAM 2 runs, recovery runs, timing)

Every GPU run reported here was done on the UCF Newton cluster: one NVIDIA H100 PCIe per job,
Slurm batch jobs, Python 3.11, torch 2.5.1+cu124 (torchvision 0.20.1), CUDA 12.4 toolkit, gcc
12.2. Each full run was split over disjoint video lists with the runner's `--videos` option so
that several jobs could run at once. Any CUDA machine with the same stack should work.

```
python3.11 -m venv sam2fr-env            # or a conda environment with Python 3.11
source sam2fr-env/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
TORCH_CUDA_ARCH_LIST="7.0;9.0" SAM2_BUILD_ALLOW_ERRORS=0 pip install -r requirements-colab.txt
```

The last line installs SAM 2.1 from github.com/facebookresearch/sam2 at the pinned commit
(package name `SAM-2`; a different `sam2` exists on PyPI) and builds its CUDA extension. It needs
a CUDA toolkit and a compiler on the machine (on a cluster: load the matching modules first).

An alternative for the SAM 2-alone runs is the Colab notebook `notebooks/run_sam2.ipynb`
together with `requirements-colab.txt` and `notebooks/colab_setup.ipynb`. Our Colab sessions
disconnected and ran out of compute units, so no reported number comes from Colab.

#### Example Slurm job (SAM 2 alone, one shard of one split)

Generic placeholders (`GPU_TYPE`, `CUDA_12_4_MODULE`, `/path/to/...`); the other GPU commands below use the same job with the
`python -m ...` line replaced.

```
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=8G
#SBATCH --gres=gpu:GPU_TYPE:1
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/logs/%x-%j.out
# submit: sbatch --export=ALL,MODEL=tiny,SPLIT=davis_val,SHARD=0,NSHARDS=1 run_sam2.sbatch
module load CUDA_12_4_MODULE GCC_MODULE
source /path/to/venv/bin/activate
export SAM2FR_DATA_ROOT=/path/to/data
set -euo pipefail
cd /path/to/this/repo
PROMPTS="$SAM2FR_DATA_ROOT/outputs/prompts/$SPLIT.json"
# every NSHARDS-th video, starting at SHARD: disjoint lists, together all videos
VIDEOS=$(python -c "import json,sys; v=sorted(json.load(open(sys.argv[1]))['videos']); print(' '.join(v[int(sys.argv[2])::int(sys.argv[3])]))" "$PROMPTS" "$SHARD" "$NSHARDS")
python -m src.sam2_runner.run --model "$MODEL" --prompts "$PROMPTS" --videos $VIDEOS
```

The runner skips videos whose output is already complete, so a job can be resubmitted.

### Data layout

Datasets, checkpoints and every generated mask stay outside the repository. Both datasets are
public and are not included:

- DAVIS 2017 (TrainVal, 480p): https://davischallenge.org/davis2017/code.html
- SA-V (the `sav_val` and `sav_test` parts): https://ai.meta.com/datasets/segment-anything-video/

Set `SAM2FR_DATA_ROOT` to one folder; every path in `configs/data.yaml` and `configs/models.yaml`
is relative to it:

```
$SAM2FR_DATA_ROOT/
  DAVIS/ImageSets/2017/val.txt          official DAVIS 2017 (480p) folders:
  DAVIS/JPEGImages/480p/<video>/*.jpg     frames
  DAVIS/Annotations/480p/<video>/*.png    indexed masks
  SA-V/sav_val/{sav_val.txt, JPEGImages_24fps/<video>/*.jpg, Annotations_6fps/<video>/<obj>/*.png}
  SA-V/sav_test/{sav_test.txt, JPEGImages_24fps/..., Annotations_6fps/...}   same layout
  checkpoints/sam2.1_hiera_tiny.pt, sam2.1_hiera_large.pt
  outputs/                              written by the code: prompts/<split>.json and
                                        <method>/<split>/{masks,signals,events}/<video>/...
```

```
export SAM2FR_DATA_ROOT=/path/to/data
python -m src.data.check --dataset davis --split val
python -m src.data.check --dataset sav --split val
python -m src.data.check --dataset sav --split test
python -m src.data.make_subset --check
```

The `src.data.check` lines compare the video counts with the expected ones (DAVIS val 30, SA-V val
155, SA-V test 150) and exit with an error on a different count; add `--full` to read every mask.
`make_subset --check` re-derives the seeded 60-video SA-V test subset (seed 5415) and compares it
with the committed `configs/splits/sav_test_subset60.txt`.

Checkpoints and the pinned official evaluators (both downloads; run once):

```
bash scripts/get_checkpoints.sh
python -m src.eval.get_evaluators
```

`get_checkpoints.sh` writes the two SAM 2.1 checkpoints into `$SAM2FR_DATA_ROOT/checkpoints`
(`--print-dir` only prints that folder). `get_evaluators` fetches the DAVIS 2017 evaluator and the
SA-V evaluator at pinned commits into `third_party/` (not tracked) and refuses a checkout that is
at another commit or modified. Both are called as libraries, unmodified.

## Reproduce

Every command takes `--help`. Steps are in run order. Each is marked:

- **GPU**: needs a GPU and the datasets (a Slurm job like the example above; only the
  `python -m ...` line changes).
- **DATA**: CPU only; needs the datasets and the masks written by the GPU steps (we ran these next
  to the masks).
- **MAC**: reads only the CSVs committed in `results/`; running the command regenerates the file
  named, and the committed file is what it produces.

Shell variables used below (set them once; `LISTS` holds one file per shard, one video name per
line: `davis_val_all.txt` and `sav_test_0of4.txt` ... `sav_test_3of4.txt`, any disjoint split of
the videos in the prompts file works, for example every 4th name of the sorted list as in the
example job; `sav_val_all.txt` is used in step 13):

```
export SAM2FR_DATA_ROOT=/path/to/data
PROMPTS=$SAM2FR_DATA_ROOT/outputs/prompts
LISTS=/path/to/video_lists
CFG=configs/recovery
```

### 0. Prompts, SAM 2 alone, scoring, failure counts

Each object is prompted with the tight box of its first annotated frame in which it is visible
(frame 0 in DAVIS), taken from the ground-truth mask of that one frame.

```
python -m experiments.sam2_runs.make_prompts --split davis_val
python -m experiments.sam2_runs.make_prompts --split sav_val
python -m experiments.sam2_runs.make_prompts --split sav_test
```

GPU: SAM 2 alone for `--model tiny` and `--model large` on every split (`davis_val`, `sav_val`,
`sav_test`), sharded over jobs as in the example job:

```
python -m src.sam2_runner.run --model tiny --prompts $PROMPTS/davis_val.json --videos $(cat $LISTS/davis_val_all.txt)
```

DATA, after all runs finished (completeness check, official scorers, failure counts):

```
python -m src.eval.check_complete
python -m experiments.sam2_runs.score_all
python -m experiments.sam2_runs.failure_stats --out results/failure_stats.csv
```

Produces `results/sam2_{tiny,large}_{davis_val,sav_val,sav_test}.csv`, their
`results/sam2_*_timing_*.csv` and `results/failure_stats.csv`. SA-V val is used only for tuning.

### 1. E1: CSRT + GrabCut baseline

Run on a Mac CPU (the CPU model is recorded in the timing CSV). SA-V scoring uses the 60-video
subset list.

```
python -m src.baseline.run --split davis_val
python -m src.baseline.run --split sav_test
python -m src.baseline.timing --split davis_val --out results/baseline_timing_davis_val.csv
python -m src.baseline.timing --split sav_test --out results/baseline_timing_sav_test.csv
python -m src.eval.score --dataset davis --split davis_val --method baseline_csrt_grabcut --out results/baseline_davis_val.csv
python -m src.eval.score --dataset sav --split sav_test --method baseline_csrt_grabcut --videos $(grep -v '^#' configs/splits/sav_test_subset60.txt) --out results/baseline_sav_test.csv
```

MAC: table and figure `results/e1.csv`, `figures/e1_jf_fps.png`.

```
python -m experiments.e1.table
```

### 2. Rule detector: tuning and freeze (SA-V val only)

DATA, once per model: per-frame signals, boxes and failure labels of SA-V val, written to
`$SAM2FR_DATA_ROOT/tune_rules`.

```
python -m experiments.tune_rules.export_sav_val --models tiny
python -m experiments.tune_rules.export_sav_val --models large
```

MAC, with those exports in place: exhaustive threshold search on SA-V val. Writes
`configs/detector/rules.yaml` and `results/rules_sav_val.csv`. After this step
`configs/detector/` is not changed.

```
python -m experiments.tune_rules.tune --models tiny large
```

### 3. E2: SAM 2 + rule detector + aligned-CSRT recovery (main result)

GPU: Tiny and Large, DAVIS val and every SA-V test shard (the example for Tiny; repeat for
`sav_test_1of4` ... `sav_test_3of4` and with `rules_csrt_large.yaml`):

```
python -m experiments.e2.run_online --config $CFG/rules_csrt_tiny.yaml --prompts $PROMPTS/davis_val.json --videos $(cat $LISTS/davis_val_all.txt)
python -m experiments.e2.run_online --config $CFG/rules_csrt_tiny.yaml --prompts $PROMPTS/sav_test.json --videos $(cat $LISTS/sav_test_0of4.txt)
```

DATA: scoring (refuses an incomplete run) writes `results/fix_rules_csrt_{tiny,large}_*.csv`
(scores, per-frame side tables, timing) and `results/events_fix_rules_csrt_*.csv` (re-prompt
events):

```
python -m experiments.e2.score --config $CFG/rules_csrt_tiny.yaml --splits davis_val sav_test
python -m experiments.e2.score --config $CFG/rules_csrt_large.yaml --splits davis_val sav_test
```

GPU, correctness check on DAVIS val: frames before the first re-prompt must equal the cached
SAM 2-alone masks (`results/events_pilot.csv`, `results/events_pilot_check.csv`; `--videos` limits
it to some videos):

```
python -m experiments.e2.pilot_check --config $CFG/rules_csrt_tiny.yaml --prompts $PROMPTS/davis_val.json --out results/events_pilot.csv
```

MAC: `results/e2.csv`, `results/events_e2.csv`.

```
python -m experiments.e2.table
```

Rerun check: five seeded DAVIS val videos are run again under a separate method name. GPU, then
DATA, then MAC (`results/e2_rerun_check.csv`, `results/fix_rerun_*.csv`):

```
python -m experiments.e2.run_online --config $CFG/rules_csrt_tiny_rerun.yaml --prompts $PROMPTS/davis_val.json --videos bmx-trees cows dog mbike-trick paragliding-launch
python -m experiments.e2.score --config $CFG/rules_csrt_tiny_rerun.yaml --splits davis_val --videos bmx-trees cows dog mbike-trick paragliding-launch
python -m experiments.e2.rerun_check
```

### 4. E3: rule ablation (Tiny)

GPU: one run per removed rule on DAVIS val and every SA-V test shard, same command as E2 with
`$CFG/rules_no_low_score_csrt_tiny.yaml`, `rules_no_area_change_csrt_tiny.yaml`,
`rules_no_centre_jump_csrt_tiny.yaml` and `rules_no_disappearance_csrt_tiny.yaml`; then DATA:
`experiments.e2.score` with each of those configs (as in step 3). DATA: recall of the frozen
detector with each rule removed (`results/e3_detector_{davis_val,sav_test}.csv`). MAC: table and
figure (`results/e3.csv`, `figures/e3_ablation.png`).

```
python -m experiments.e3.detector_eval --model tiny --splits davis_val sav_test
python -m experiments.e3.table
python -m experiments.e3.figure
```

### 5. E4: detector threshold sweep (SA-V val)

MAC, with the step 2 exports: `results/e4.csv`, `figures/e4_pr_curve.png`.

```
python -m experiments.e4.sweep --models tiny large
python -m experiments.e4.figure
```

### 6. E5: learned detector (Tiny)

MAC, with the step 2 exports: fits the logistic regression on SA-V val; writes
`configs/learned/logreg_tiny.json` and its `.sha256`, `results/e5_detector.csv` and
`results/e5_weights.csv`. GPU: the real system with the learned detector on the test sets, then
DATA scoring, then MAC table (`results/e5.csv`).

```
python -m experiments.e5.train --models tiny
python -m experiments.e5.run_learned --config $CFG/learned_csrt_tiny.yaml --prompts $PROMPTS/davis_val.json --videos $(cat $LISTS/davis_val_all.txt)
python -m experiments.e5.score --config $CFG/learned_csrt_tiny.yaml --splits davis_val sav_test
python -m experiments.e5.table
```

(`run_learned` is repeated for the four SA-V test shards.)

### 7. E6: does the fix matter less for the stronger model?

MAC (`results/e6.csv`, from the E2 files and the failure counts):

```
python -m experiments.e6.table
```

### 8. E7: oracle study (all oracle runs are named `oracle`)

GPU, Tiny, three arms: oracle flags with CSRT boxes, rule detector with oracle boxes, oracle flags
with oracle boxes (`configs/oracle/oracle_flags_csrt_tiny.yaml`, `rules_oracle_box_tiny.yaml`,
`oracle_flags_oracle_box_tiny.yaml`), on DAVIS val and every SA-V test shard. Oracle arms read
ground truth by design and are never reported as the real system.

```
python -m experiments.e7.run_oracle --config configs/oracle/oracle_flags_csrt_tiny.yaml --prompts $PROMPTS/davis_val.json --videos $(cat $LISTS/davis_val_all.txt)
python -m experiments.e7.score --config configs/oracle/oracle_flags_csrt_tiny.yaml --splits davis_val sav_test
```

DATA: check that all arms used the same prompts and videos (`results/e7_arms_check.csv`). MAC:
`results/e7.csv`.

```
python -m experiments.e7.check_arms
python -m experiments.e7.table
```

### 9. E8: CSRT re-initialised at the last good frame versus continuous tracking

GPU: Tiny with `$CFG/rules_csrt_continuous_tiny.yaml`, run and scored like E2. DATA: which
re-prompts were wrong (needs ground truth; writes `results/*_reprompts.csv`). MAC: table and
figure (`results/e8.csv`, `figures/e8_jf.png`).

```
python -m experiments.e2.run_online --config $CFG/rules_csrt_continuous_tiny.yaml --prompts $PROMPTS/davis_val.json --videos $(cat $LISTS/davis_val_all.txt)
python -m experiments.e2.score --config $CFG/rules_csrt_continuous_tiny.yaml --splits davis_val sav_test
python -m experiments.e8.wrong_reprompts --config $CFG/rules_csrt_tiny.yaml --splits davis_val sav_test
python -m experiments.e8.wrong_reprompts --config $CFG/rules_csrt_continuous_tiny.yaml --splits davis_val sav_test
python -m experiments.e8.table
python -m experiments.e8.figure
```

### 10. E9: what the fix costs

GPU, on its own GPU (not shared): time per component on three seeded DAVIS val videos
(`results/e9.csv`).

```
python -m experiments.e9.time_components --prompts $PROMPTS/davis_val.json --models tiny large --repeats 3 --out results/e9.csv
```

### 11. Main table

MAC: `results/main_table.csv` and `results/main_table.tex`.

```
python -m src.eval.tables
```

### 12. E10: overlays, demo video, failure types

MAC: the clips are chosen by a written rule from the E2 per-video results (`results/e10_selection.csv`).
DATA: overlay figures `figures/e10_*.png` and the demo video (written outside the repository).

```
python -m experiments.e10_overlays.select
python -m experiments.e10_overlays.overlays --selection results/e10_selection.csv --figures-dir figures
python -m scripts.make_demo --selection results/e10_selection.csv --out /path/to/e10_demo.mp4
```

Failure types: the first command draws a seeded sample of 40 flagged failures
(`results/e10_types_sample.csv`) and writes clips and a template into a folder outside the repo
(DATA). `results/e10_types_labels.csv` holds the type given to each sample; the second command
validates it and counts the types (MAC, `results/e10_types.csv`).

```
python -m experiments.e10_types.sample --clips-dir /path/to/e10_types
python -m experiments.e10_types.count --labels results/e10_types_labels.csv
```

### 13. E11 (extension): verified recovery

A rule that accepts or rejects each candidate re-prompt, tuned on SA-V val only. GPU: accept-all
runs with candidate logging on SA-V val (Large on the 60-video subset drawn by
`experiments.verify.draw_subset`); DATA: label each candidate with its gain over SAM 2 alone;
MAC: choose the thresholds and write `configs/verify/verify.yaml`, `results/verify_sav_val.csv`.

```
python -m experiments.verify.draw_subset
python -m experiments.e2.run_online --config $CFG/rules_csrt_tiny.yaml --prompts $PROMPTS/sav_val.json --videos $(cat $LISTS/sav_val_all.txt) --log-candidates
python -m experiments.verify.label_candidates --config $CFG/rules_csrt_tiny.yaml
python -m experiments.verify.tune
```

Then, with the frozen setting, GPU on DAVIS val Tiny, DATA scoring and the check against SAM 2
alone, and MAC table (`results/e11.csv`, `results/events_e11.csv`):

```
python -m experiments.e2.run_online --config $CFG/verified_rules_csrt_tiny.yaml --prompts $PROMPTS/davis_val.json --videos $(cat $LISTS/davis_val_all.txt)
python -m experiments.e2.score --config $CFG/verified_rules_csrt_tiny.yaml --splits davis_val
python -m experiments.verify.pilot_check --config $CFG/verified_rules_csrt_tiny.yaml --prompts $PROMPTS/davis_val.json --out results/verify_pilot_check_verified_rules_csrt_tiny_davis_val.csv
python -m experiments.verify.table --models tiny --splits davis_val
```

### 14. E12 (extension): where recovery helps and where it hurts

MAC, analysis only (some of its bins use ground truth and say so in their output):
`results/e12_by_quality.csv`, `results/e12_false_alarms.csv`, `results/e12_upper_bound.csv`,
`results/e12_types_outcome.csv`, and the figures `figures/e12_by_quality.png`,
`figures/e12_false_alarms.png`, `figures/e7_decomposition.png`.

```
python -m experiments.e12.by_quality
python -m experiments.e12.false_alarms
python -m experiments.e12.upper_bound
python -m experiments.e12.types_outcome --labels results/e10_types_labels.csv
python -m experiments.e12.figures
```

### 15. E13 (extension): a stronger re-prompt box

Pilot on SA-V val only (CPU job on cached SAM 2-alone outputs, sharded over videos, then merged;
Tiny and Large), then the choice of box source and gate per model. DATA for the pilot, MAC for the
choice (`results/e13_pilot.csv`, `results/e13_gate_grid.csv`, `results/e13_choice.csv`,
`configs/recovery/box_gate_<model>.yaml` on a go). The ViT tracker model file
(`object_tracking_vittrack_2023sep.onnx`, OpenCV model zoo) goes under
`$SAM2FR_DATA_ROOT/models/vittrack/` (the config `configs/recovery/vit.yaml` pins its sha256).

```
python -m experiments.e13.pilot --model tiny --shard 0 --nshards 8   # shards 0..7, then:
python -m experiments.e13.pilot --model tiny --merge                 # same for --model large
python -m experiments.e13.choose
```

The run configs are written from the choice, never by hand (a model that is a no-go gets none):

```
python -m experiments.e13.make_configs
```

Test runs only after the choice is committed and tagged `box-frozen`. GPU: Tiny on DAVIS val and every
SA-V test shard, (a) with the chosen box and no gate and (b) with the frozen gate; Large (b) only.
`make_configs --list` names each run; when the chosen source is CSRT, variant (a) is the existing
E2 (`rules_csrt_tiny.yaml`) or E8 (`rules_csrt_continuous_tiny.yaml`) run and is not run again. The
example is for one gated Tiny run; repeat for the other shards and configs:

```
python -m experiments.e2.run_online --config $CFG/rules_gated_<arm>_tiny.yaml --prompts $PROMPTS/davis_val.json --videos $(cat $LISTS/davis_val_all.txt)
python -m experiments.e2.run_online --config $CFG/rules_gated_<arm>_tiny.yaml --prompts $PROMPTS/sav_test.json --videos $(cat $LISTS/sav_test_0of4.txt)
```

DATA: scoring (as step 3), the wrong re-prompt file (as step 9; also run it for
`rules_csrt_large.yaml`) and the identity check: every video where no re-prompt happened must equal
SAM 2 alone on every frame, and every video must equal it before its first re-prompt
(`results/e13_gated_check_<method>_<split>.csv`, exit status 1 on a difference):

```
python -m experiments.e2.score --config $CFG/rules_gated_<arm>_tiny.yaml --splits davis_val sav_test
python -m experiments.e8.wrong_reprompts --config $CFG/rules_gated_<arm>_tiny.yaml --splits davis_val sav_test
python -m experiments.e13.check_gated --config $CFG/rules_gated_<arm>_tiny.yaml --splits davis_val sav_test
```

MAC: `results/e13.csv` (and `results/e13.tex`) with SAM 2 alone, E2, variant (a), variant (b) and the
E7 rules + oracle box row (marked oracle), with paired 95% bootstrap intervals against SAM 2 alone and
against E2, improved / worse / unchanged videos, re-prompts, wrong re-prompts, gated events and FPS;
and `figures/e13_ladder.png`:

```
python -m experiments.e13.table
python -m experiments.e13.figure
```


## Detailed results

### Main table

`results/main_table.csv` (same rounding as `python -m src.eval.tables`): J&F in percent with a 95%
bootstrap interval over videos (10,000 resamples, seed 5415); delta is the paired difference to
SAM 2 alone; better / worse / same counts videos. FPS is frames per second of compute on the
hardware shown (the baseline ran on an Apple M4 CPU, recorded as `arm`; SAM 2 on an NVIDIA H100 PCIe
GPU), so baseline and SAM 2 speeds are not a same-hardware comparison. DAVIS 2017 val: 30 videos,
61 objects. SA-V test subset: 60 videos, 105 objects.

| Method | DAVIS J&F (%) | DAVIS delta | DAVIS better / worse / same | DAVIS FPS | SA-V J&F (%) | SA-V delta | SA-V better / worse / same | SA-V FPS | Hardware |
|---|---|---|---|---|---|---|---|---|---|
| CSRT + GrabCut | 34.8 [30.1, 39.7] | -- | -- | 0.67 | 25.5 [21.1, 29.7] | -- | -- | 0.95 | CPU: arm |
| SAM 2 Tiny | 83.9 [77.1, 89.7] | -- | -- | 8.51 | 70.6 [65.1, 75.8] | -- | -- | 11.71 | GPU: NVIDIA H100 PCIe |
| SAM 2 Tiny + fix | 82.9 [75.5, 89.4] | -1.1 [-3.1, +0.5] | 5 / 4 / 21 | 4.62 | 66.7 [61.1, 71.9] | -3.9 [-8.6, +0.6] | 17 / 35 / 8 | 1.15 | GPU: NVIDIA H100 PCIe |
| SAM 2 Large | 87.0 [80.3, 92.6] | -- | -- | 5.87 | 76.7 [71.5, 81.2] | -- | -- | 6.22 | GPU: NVIDIA H100 PCIe |
| SAM 2 Large + fix | 86.5 [80.1, 91.9] | -0.5 [-1.6, +0.5] | 2 / 5 / 23 | 2.97 | 69.5 [63.6, 75.1] | -7.2 [-11.5, -3.2] | 15 / 37 / 8 | 0.83 | GPU: NVIDIA H100 PCIe |

The fix lowers J&F in all four model x test-set cells. The interval of the change includes zero on
DAVIS val for both models and on the SA-V test subset for Tiny; it lies entirely below zero only for
Large on the SA-V test subset. More videos get worse than get better in every cell except Tiny on
DAVIS val (5 better, 4 worse). The fix also runs at about half the speed of SAM 2 alone or less,
because each re-prompt re-runs the frames before it (E9 times the components). The oracle study
(E7) and the extensions (E11, E12, E13) explain this; their tables are in `results/`.

### Where to find each result

| Experiment | Question | Table | Figure |
|---|---|---|---|
| E1 | Baseline vs SAM 2 alone, speed | `results/e1.csv` | `figures/e1_jf_fps.png` |
| E2 | Full system vs SAM 2 alone; seeded rerun check | `results/e2.csv`, `results/main_table.csv`, `results/e2_rerun_check.csv` | |
| E3 | Rule ablation (Tiny) | `results/e3.csv` | `figures/e3_ablation.png` |
| E4 | Threshold sweep on SA-V val | `results/e4.csv`, `results/rules_sav_val.csv` | `figures/e4_pr_curve.png` |
| E5 | Rules vs learned detector (Tiny) | `results/e5.csv` | |
| E6 | Tiny vs Large | `results/e6.csv` | |
| E7 | Oracle study: detector or box? (Tiny) | `results/e7.csv` | `figures/e7_decomposition.png` |
| E8 | CSRT re-initialised vs continuous (Tiny) | `results/e8.csv` | `figures/e8_jf.png` |
| E9 | Cost of each component | `results/e9.csv` | |
| E10 | Qualitative results, failure types | `results/e10_*.csv` | `figures/e10_*.png` |
| E11 | Verified recovery | `results/e11.csv`, `results/verify_sav_val.csv` | |
| E12 | Where recovery helps or hurts | `results/e12_*.csv` | `figures/e12_*.png` |
| E13 | Stronger, independent re-prompt box | `results/e13*.csv` | `figures/e13_ladder.png` |

### Extension E13: a stronger re-prompt box

E7 shows that the CSRT re-prompt box is the main reason the fix loses J&F. E13 asks whether an
independent tracker does better. A pilot on SA-V val only replayed six box sources and a gate at
every detector flag (`results/e13_pilot.csv`, `results/e13_gate_grid.csv`). For both models it chose
OpenCV's ViT tracker run continuously from the first prompt, re-prompting only when the tracker's
score is at least 0.6 (`results/e13_choice.csv`). The choice was frozen (tag `box-frozen`) before
any test run. Table: `results/e13.csv`, figure: `figures/e13_ladder.png`. Delta is the change in
J&F in points against SAM 2 alone, with the paired 95% bootstrap interval over videos. Re-prompts
are followed in brackets by the wrong ones: re-prompts after which the method's own mask has IoU < 0.5
with the ground-truth mask at the re-prompted frame, or at the first annotated frame after it on SA-V
(as in E8). SA-V is annotated on every fourth frame, so this rule also counts some correct re-prompts
on fast objects as wrong; `results/e13.csv` gives the
counts at annotated frames only as well (`reprompts_exact`, `wrong_exact`).

| Model | Method | DAVIS delta | DAVIS better / worse / same | DAVIS re-prompts (wrong) | DAVIS FPS | SA-V delta | SA-V better / worse / same | SA-V re-prompts (wrong) | SA-V FPS |
|---|---|---|---|---|---|---|---|---|---|
| Tiny | SAM 2 alone | -- | -- | -- | 8.51 | -- | -- | -- | 11.71 |
| Tiny | rules + CSRT (E2) | -1.1 [-3.1, +0.5] | 5 / 4 / 21 | 32 (15) | 4.62 | -3.9 [-8.6, +0.6] | 17 / 35 / 8 | 537 (321) | 1.15 |
| Tiny | rules + ViT, no gate | -0.5 [-1.4, +0.2] | 4 / 5 / 21 | 16 (13) | 7.50 | -6.0 [-9.4, -2.7] | 10 / 29 / 21 | 129 (82) | 4.99 |
| Tiny | rules + ViT + gate | +0.1 [+0.0, +0.3] | 3 / 0 / 27 | 3 (1) | 9.06 | +0.1 [-0.6, +0.9] | 4 / 6 / 50 | 17 (7) | 8.30 |
| Tiny | rules + oracle box (E7, oracle) | +0.2 [-0.4, +0.6] | 7 / 3 / 20 | 29 | 6.36 | +3.5 [+0.7, +6.4] | 32 / 10 / 18 | 199 | 3.58 |
| Large | SAM 2 alone | -- | -- | -- | 5.87 | -- | -- | -- | 6.22 |
| Large | rules + CSRT (E2) | -0.5 [-1.6, +0.5] | 2 / 5 / 23 | 31 (18) | 2.97 | -7.2 [-11.5, -3.2] | 15 / 37 / 8 | 531 (297) | 0.83 |
| Large | rules + ViT + gate | -0.8 [-2.5, +0.0] | 0 / 1 / 29 | 2 (1) | 5.38 | -0.6 [-1.5, +0.0] | 0 / 3 / 57 | 7 (2) | 5.03 |

With the gate, the ViT box changes little. Tiny gains +0.1 on both test sets. On DAVIS val no video
got worse and 3 got better: a small non-negative change, not a significant gain. Large loses 0.8 and
0.6, with intervals that reach zero from below. The gate blocks almost every re-prompt (on SA-V test
1291 for Tiny and 1522 for Large, all for a low tracker score), so the gated system stays close to
SAM 2 alone and loses much less than E2. On SA-V test it is +4.0 [-0.3, +8.6] (Tiny) and
+6.6 [+2.4, +11.0] (Large) points better than E2 (`delta_vs_e2`). Without the gate the ViT box is no
better than CSRT: Tiny on SA-V test is -6.0 against -3.9 for E2, a paired difference of -2.2
[-7.1, +2.6], although it re-prompts about four times less often. The oracle box (E7, Tiny only)
reaches +3.5 [+0.7, +6.4] on SA-V test, so a better box would still help, but the trackers tried here
do not provide one: in the pilot, at real failures, no box source gave a box whose IoU with the ground-truth box (a box comparison, unlike the mask-based
wrong count above) was at least 0.5 more than 34% of the time (`real_good_box_share`, view `exact`). Every worse case is
kept. Large's four worse videos are kite-surf (one object -47 points after one re-prompt),
sav_040678 (-37 after one re-prompt), sav_025271 (one object -17 after three re-prompts) and
sav_041173 (-4.5 after one re-prompt). The gated runs reach 8.3 (Tiny) and 5.0 (Large) FPS on
SA-V test against 11.7 and 6.2 for SAM 2 alone, because the tracker runs on every frame. On DAVIS val
the FPS differences to SAM 2 alone are within the run-to-run variation of separate jobs.

## Team and credits

The two of us worked side by side for most of the project, discussing the design, debugging and
checking results together; the list below shows who wrote and committed each part of the code.

- **Shreshta Reddy Saireddy** wrote the SAM 2.1 install and setup, the SAM 2 runner
  (`src/sam2_runner/`), the official-scorer wrappers and completeness check (`src/eval/score.py`,
  `davis_scores.py`, `sav_scores.py`, `evaluators.py`, `get_evaluators.py`, `check_complete.py`,
  `completeness.py`, `rows.py`), the failure labels (`src/detection/labels.py`), the SAM 2 run
  helpers (`experiments/sam2_runs/`: prompts, scoring, failure counts), the checkpoint download
  script and the notebooks `notebooks/run_sam2.ipynb` and `notebooks/sam2_smoke.ipynb`.
- **Vedith Reddy Kommula** wrote the data loaders, the CSRT + GrabCut baseline, the oracles, the
  aligned CSRT and box check, the rule and learned detectors, the recovery module and online runner,
  the bootstrap and tables, the ViT and motion box sources and the gate, experiments E1 to E13, the
  figures and the demo video.
- **Third party, used unmodified:** SAM 2.1 (Meta, github.com/facebookresearch/sam2, pinned commit in
  `requirements-colab.txt`), the DAVIS 2017 evaluator and the SA-V evaluator (pinned commits,
  fetched by `src.eval.get_evaluators`), the DAVIS 2017 and SA-V datasets, OpenCV (CSRT, GrabCut, the
  ViT tracker) and the VitTrack model `object_tracking_vittrack_2023sep.onnx` from the OpenCV model zoo
  (sha256 pinned in `configs/recovery/vit.yaml`).
