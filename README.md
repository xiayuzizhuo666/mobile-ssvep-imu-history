# Mobile SSVEP: IMU reference history and estimator configuration

Code and frozen analysis outputs for the manuscript **How IMU Reference History and Estimator Choice Affect SSVEP Decoding Across Treadmill Speeds**. The study examines the joint effect of reference history and estimator configuration; it does not establish a general ranking of RLS and OLS.

The `paper-v1` tag identifies the reproducibility snapshot corresponding to the 2026-12-03 editorial revision. This repository contains analysis scripts, pinned dependencies, public-data manifests and derived results, not the manuscript, raw EEG/IMU recordings, or private review material. Public availability is not evidence of conference acceptance.

For double-blind review, use a separate anonymized snapshot rather than linking this account or its Git history from the submission. Keep the public `paper-v1` snapshot available after review even if a temporary review mirror is retired.

The frozen input inventory is `all_speeds/manifest.json`. Each entry gives the participant, session, original OSF download URL, local filename and SHA-256. The source dataset is [Lee et al.](https://doi.org/10.1038/s41597-021-01094-4), deposited at [OSF](https://doi.org/10.17605/OSF.IO/R7S9B). The snapshot was verified on 2026-11-25. This date identifies the verification, not a numbered OSF release. Data are retrieved directly from the deposited files. The archive contains code, manifests and derived results. Allow about 3 GB for input data in addition to the software environment.

## Checking the archived results without rerunning experiments

After installing the pinned requirements in a Python 3.13.14 environment, the following commands use only the included derived results and historical timing logs; they neither download data nor rerun EEG decoding or wall-clock replay:

```sh
python review_statistics.py --archived
python plot_complete_cohort.py --archived
python reproduce.py historical-timing
```

The first command reconstructs the 11-test exploratory Holm family and mixed-model inference using the archived REML variance components. It does not refit those variance components. The mixed-model refit is part of the offline stage below. The interaction is 11.3773049645 pp (pointwise 95% CI [4.7333536476, 18.0212562815], Holm-adjusted p=0.0200712785). The raw running RLS-96 minus OLS-6 paired mean is 7.87 pp; the model-based running estimate is 8.15 pp. These are different estimands, not conflicting versions of the same number. All contrasts are calculated before rounding, with recordings equally weighted.

The 2026-12-03 editorial check reaggregated the archived per-window predictions, refitted the existing REML models, reconstructed the statistical summaries, and reproduced the historical timing summaries. All 845 locally cached source files matched the frozen manifest hashes. One public EEG event table was also re-downloaded from its archived OSF URL and matched its hash; the remaining URLs were not re-downloaded. This check did not rerun the EEG preprocessing/decoding experiments, refit Oz amplitudes from raw EEG, or collect new timing measurements.

## Running from a clone or extracted release

Use Python 3.13.14 in a new virtual environment. Commands below use its active interpreter. Full offline analyses are CPU intensive. Lower the worker count if memory is limited.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py fetch
python reproduce.py verify
python reproduce.py offline --workers 2
python reproduce.py ablation --workers 2
python review_statistics.py
python running_reanalysis/check_nlms.py
python reproduce.py historical-timing
```

Run these commands from the directory containing this README. The packages in requirements.txt describe the clean offline rerun. The worker processes limit numerical libraries to one thread. Historical host timing is supplied as measured and is aggregated from individual class timestamps. Original benchmark package versions were not recorded with those timestamps. To measure the same pipeline on your own host use `python reproduce.py new-timing`. Timing changes with hardware, system load and numerical libraries. Use separate clones or extracted releases for independent runs. The all-speed evaluator resumes completed recording outputs in its own sessions directory. The supplied reference outputs are kept in a separate directory so they do not cause a fresh run to skip any recording.

## Inputs and participants

The download command uses the archived OSF file URLs. Each input is verified before use. Do not substitute another file when a checksum fails. The manifests span the 24 identifiers and four speeds, including partial or empty sessions. EEG and IMU must both exist. EEG-only s12 at 0.8 m/s does not enter the comparison. At 2.0 m/s the two signals and both event tables for s5 and s18 match byte for byte. The primary analysis counts that payload once under s5. The mixed-model sensitivity relinks it to s18. See duplicate_files.csv for the eight individual URLs and full hashes. The cohort table lists one row for every identifier and speed. Empty file sets indicate missing data, without assigning a reason for absence.

## Analysis and statistical units

1. Convert BrainVision integer samples using per-channel scales. Align the six forehead accelerometer and gyroscope axes to the EEG time grid. Decode the same five 1.5-s windows per marked trial. Magnetometer channels are present in the archive and omitted by design.
2. Count correct predictions within each recording. Average these percentages across recordings with equal weight. Overlapping windows from one recording do not contribute separate observations to a paired test.
3. Compare OLS with four alternatives within each moving speed. Apply Holm adjustment jointly to these 12 paired tests. Summarize standing descriptively. Mixed models use categorical speed and a participant random intercept. Use the separate family of three trial-sensitivity comparisons as specified in the paper. The ten pairwise ablation contrasts and the estimator-by-history interaction form one exploratory Holm family of 11. Intervals are pointwise. Other running controls, duration comparisons and Oz amplitudes have descriptive pointwise intervals.
4. In the trial-sensitivity analysis, keep all windows from one trial in the same fold and filter each trial separately. Fit frozen OLS on the other four folds. This split evaluates transfer of regression coefficients. The historical split used to choose window duration is unknown.
5. For the running ablation, compare instantaneous and 16-tap references within each estimator. Only past and present IMU samples enter each tap vector. The common offline preprocessing and FBCCA filters are bidirectional. OLS-96 uses an SVD projection with threshold 750 times machine epsilon times the largest singular value. RLS-6 and RLS-96 use the same forgetting factor and prior. The separate 96-input NLMS control uses zero initial coefficients, step 0.5 and denominator offset 1e-8 in the native input units. These choices were fixed before calculating the ablation. They were not tuned against target labels.

## Code and results

| Component | Entry point | Output |
|---|---|---|
| Running predictions, short-window cross-validation, Oz waveforms | running_reanalysis/analyze.py and summarize.py | window_predictions.csv, participant_accuracy.csv, paired_differences_pp.csv, target_summary.csv |
| Four speeds and five main comparators | all_speeds/evaluate.py and summarize.py | window_predictions.csv, group_accuracy.csv, paired_comparisons.csv, ica_audit.csv |
| Mixed model, ridge and bidirectional controls | reviewer_revision/mixed_sensitivity.py and running_controls.py | mixed_sensitivity.csv and control_summary.csv |
| Reference history and NLMS | running_reanalysis/ablation.py | ablation/recordings.csv, contrasts.csv and per-window predictions with effective ranks |
| Figure 2(a–c) | running_reanalysis/plot_results.py | running_comparisons.pdf |
| Replay | all_speeds/replay.py | packet-level decisions, calibration records and derived latency summaries |

The stratified trial permutation and FastICA time-point subsampling use NumPy default_rng with seed 20261120. FastICA uses random_state 0, followed by 1 on retry. The paired methods, ablation and Holm adjustment are deterministic given their inputs. The OSF authors' acquisition protocol is documented in the data descriptor. Replay uses the first eight trials of each s1 session for ICA calibration. Only the subsequent trials enter the timing comparison.

The study has no artifact-free EEG reference, no independent historical window-selection log, and no instrumented closed-loop feedback measurement. The scientific outcomes are target identification and stimulus-locked scalp amplitude. The measured latency ends when the software emits the class.

After the offline and ablation stages, run python check_results.py to compare window labels and numerical summaries against reference_outputs. The archived timing records are in archived_timing.

The ablation stage also runs a retrospective duration check for 0.5, 1.0, 1.5 and 2.0 seconds. Every candidate uses the same five start times and 15 runs. All four paired RLS-96 minus OLS-6 contrasts are reported. No duration is selected by this check. The final row in contrasts.csv is the paired difference between the RLS and OLS lag effects. See statistical_flow.pdf for the supplementary statistical design.

## Tables and figures from recording-level outputs

Run `python review_statistics.py --archived` to reproduce Figure 2(d), Figure 3, the full set of paired ablation contrasts, and Table I model inference from the shipped outputs. Use `python review_statistics.py` after the offline and ablation stages for newly generated outputs. Files are written to `review_outputs/`. The interaction is the 16-tap minus one-tap change under RLS minus the corresponding change under OLS. Each raw p value comes from a two-sided paired t test with 14 degrees of freedom. Cohen's dz is the paired mean divided by the sample SD of that difference. The 95% intervals are pointwise.

For each allocation of the duplicate, the model output provides the estimated mean paired difference, standard error and model-based normal interval at each speed. The three-degree-of-freedom omnibus Wald test evaluates equality of the four means. Both use plug-in REML variance components. The model describes the 83 observed sessions. The raw-input NLMS check uses the first 1,024 filtered samples from each of the 15 running recordings and reports relative errors against an independent triangular solve.

## Figure 4: paired accuracy across speeds

Run `python plot_complete_cohort.py --archived` to generate the complete-cohort plot and its source values from the archived per-recording correct counts. Use `python plot_complete_cohort.py` after the offline stage to plot new outputs. Each line joins the observed differences at four speeds for one participant. The primary allocation assigns the duplicated running payload to s5. Each of the 14 complete participants receives equal weight in the mean at each speed. Outputs are in `review_outputs/complete_cohort.pdf` and `review_outputs/complete_cohort_differences.csv`.
