# Generalized additive mixed models for the de Varda data

This directory contains the reanalysis used in the revised paper. The original notebooks and the earlier linear and additive analyses are preserved separately.

- [Primary results](results/contrasts.csv) and [correspondence with the original figures](results/original_highlights.csv)
- [Direct comparisons against surprisal](results/vs_surprisal.csv) and [paired differences across ERP components](results/erp_interactions.csv)
- [Without frequency](results/no_frequency.csv), [joint adjustments](results/frequency_families.csv) and [changes in the gain from surprisal](results/surprisal_gains.csv)
- [Disjoint cloze panels](results/cloze_panels.csv), [including skipped words](results/including_skips.csv) and [averaging](results/averaging.csv)
- [Variance components](results/components.csv), [single-split mgcv check](results/replica_bam_check.csv), [estimator agreement](estimator_agreement.csv) and [figures](figures/)

## Findings

Of 442 primary contrasts, 40 pass Holm correction within outcomes. They comprise 10 for cloze probability, 18 for cloze entropy and 12 for predictability ratings. All 22 originally highlighted gains for these outcomes survive. None of the 137 originally highlighted ERP or reading-time gains does. Joint correction over the 442 tests retains 35 contrasts.

Surprisal ranks first for all four reading times with both language models. No measure reliably improves on the controls for reading times or ERPs. No alternative reliably beats surprisal for these outcomes. Surprisal outperforms probability on individual ratings. The two yield similar estimates for cloze probability and both outperform IV. Expected next-token probability outperforms next-token entropy for cloze entropy, including in disjoint respondent panels.

When frequency is omitted, no individual measure reliably improves on the reduced controls for ERPs or reading times. GPT-Neo surprisal beats expected next-token probability for the N400 in this specification. The adjusted p-value is 0.0248 across the 30 tests without frequency and 0.0497 across both specifications. The latter value varies from 0.062 to 0.038 between halves of the bootstrap run. This exploratory result is sensitive to Monte Carlo error.

The [simulation check](results/stability.csv) divides the draws within each resampling scheme into halves and quarters. Both halves retain exactly the same 40 primary decisions. One quarter loses three GPT-Neo cloze-entropy comparisons. For this check the adjusted column uses the primary families, the matched 60-test families for frequency and the separate task families for changes in gain. The start column indexes the first draw of a block from zero.

## Reading the results

Each estimate subtracts the reference model's held-out R² from the target model's. A negative value favors the reference. Both sides have the same controls, responses, partitions and bootstrap draws. The controls are word length, log frequency and sentence position. Reading times also use length, frequency and every added predictor one and two words back. Only words with two genuine usable predecessors enter those regressions.

| Code | Measure |
| --- | --- |
| B | Controls |
| S | Surprisal |
| P | Probability |
| I | Information value |
| H | Next-token entropy (expected next-symbol surprisal) |
| Q | Expected next-token probability |
| D | Expected next-token information value |
| V | Expected sequence information value |
| L | Sequence entropy |

A two-letter code adds both terms. For example, SL minus S tests whether sequence entropy adds to surprisal. L minus S replaces surprisal with sequence entropy. SL minus SH replaces next-token entropy with sequence entropy while retaining surprisal. None of these comparisons tests equivalence.

We fit Gaussian additive mixed models with identity links, a separate natural cubic spline for each term and independent random intercepts and linear slopes by participant and by sentence. Each passage in these data is one sentence. Slopes apply to each current language-model measure. We fix the four degrees of freedom per smooth using five knots at equally spaced quantiles of the distinct design values, including both endpoints. We use the full predictor design for this choice and for the fixed scales. Only training responses enter estimation. For each fold the native solver estimates variance components by quadratic moments, truncates negative component estimates at zero and solves the generalized least-squares problem. The [reference checks](verify.py) use explicit repeated rows and dense mixed-model equations. Held-out predictions include only the population intercept and smooths. This is a fixed-rank GAMM. The separate [REPLICA check](replica_bam.py) runs RGamModel with mgcv::bam, fREML and re_predict="exclude" on one test cell per outcome for selected GPT-2 models. Its smoothing and variance estimation differ. Its 46 fits are a prediction check and do not enter any significance test.

We score individual observations for ERPs, eye movements, self-paced reading and ratings. REPLICA independently reconstructs the source means for each of the ten reading and ERP measures ([audit](results/replica_inputs.csv)). We retain the Aligned artifact exclusions. Applying the separate source EEG rejection flag removes a further 35 of 31,591 trials and moves the 32-cycle estimates by at most 0.000037 in absolute R² ([observed-data sensitivity](results/erp_rejection.csv)). Each of the 16 participant-fold by sentence-fold test cells holds out both axes from training. For cloze we fit to individual contributions whose mean is exactly the smoothed item statistic. We recompute the support, counts and smoothing in every resample. The primary test predicts distributions for new sentences with the full panel. The split-panel sensitivity analysis also holds out respondents. We resample people within lists. Masked IDs prevent identifying the same person across lists. Each bootstrap copy has its own random effect and all copies stay together for splitting.

The [REPLICA](https://replicaverse.org/) crossed refit statistic in [report.py](report.py) takes the paired differences for 32 observed partition cycles and 1,000 draws each of participants, sentences and both, each with two independently randomized cycles. Every draw refits all models. REPLICA estimates the covariance across cycles, applies the finite-sample Schütt correction with priority to the larger single-factor bound, adds the estimated partition variance of the observed mean, and uses a two-sided t reference with min(participants, sentences) − 1 degrees of freedom. We also report a conservative smallest-list degrees-of-freedom sensitivity for norming tasks. The approximation has no calibration guarantee for this combination of R², list stratification, cloze statistics and sparse data. The inference conditions on the language-model estimates. Randomness from drawing new model continuations is outside its scope.

Intervals are pointwise 95% intervals. The primary Holm families contain 40 two-sided tests per ERP or reading outcome, 12 each for ratings and cloze probability and 18 for cloze entropy, including both models. The exploratory replacement analysis includes 134 new contrasts, counting 48 reversed contrasts only once. We report the expanded families separately. The no-frequency analysis uses 30 tests per outcome. The matched 60-test families additionally include the same 30 tests with frequency for each ERP or reading outcome. The change in surprisal gain is paired within each draw and adjusted over 8 reading, 12 ERP or 6 norming comparisons. The ERP timing analysis has a single family of 90 differences of differences.

## Reading the plots

Each bar and its dot show the same point estimate. For a model comparison this is the mean paired difference in held-out R² across the 32 observed cycles. The black lines show the pointwise 95% intervals from the corrected two-factor bootstrap. The color key applies to shaded bars. Solid blue bars for cloze and rating gains do not encode a significance level.

The two scatterplots retain the original axes. Small dots show the observed means for the 1,466 eligible word positions. We order the positions by each predictor and split them into 20 groups of 73 or 74. Circles and squares show the observed and predicted group means at the same mean predictor value. The predictions include the controls and use only the population terms of the held-out GAMM. For ratings we average over respondents within each position, then over cycles. The scoring code still evaluates individual ratings. For cloze we score each position. The correlations use the ungrouped item means.

The [plot data](results/prediction_plot.csv) contain only the group summaries. The [replay](prediction_plot.py) checks the underlying predictions against every cycle's score and the reported R² before grouping them for display. Sampling diagnostics, archived runtimes and predictor correlations are descriptive.

## Reproduce the analysis

Follow the [input instructions](../README.md#inputs-for-a-full-refit) for the source archives, participant spreadsheets and checksums. The committed per-context estimates and aggregate tables support verification without access to those records. No weights, participant records, individual predictions or bootstrap samples are distributed here.

From the repository root, use Python 3.12 with a REPLICA source checkout. The computation used revision `4df9e72a01b1f9d2d6e91472b18ddbbb5650b9cf` and its pinned [predictor store](https://huggingface.co/datasets/replicaverse/replica-predictors/tree/3b020fd6616088a86f6c602c335853132225e3d9). REPLICA's crossed summary and study-specific APIs are version dependent. Set REPLICA_ROOT to a compatible checkout. The table audit only needs NumPy, SciPy, pandas and statsmodels.

```bash
export PYTHONPATH="$PWD/analysis/schutt:$REPLICA_ROOT/src"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd analysis/schutt/gamm
python -m pip install -r requirements.txt
python audit.py
python export.py
```

The original font, Times New Roman, must be installed for figure generation. The plots reuse the layouts of [analysis.ipynb](../../emnlp2024/analysis.ipynb). Error bars are computed from crossed resampling. Colors use Holm-adjusted p-values wherever the original plots encoded significance. The sampling diagnostics replace unavailable archived resample statistics with normalized RMSE and Pearson agreement against 512 draws. The archived timings do not identify the model.

For a full refit, install a C++17 compiler and Eigen (set EIGEN_INCLUDE or install RcppEigen). The solver uses Accelerate on macOS and OpenBLAS elsewhere. Each worker should use one BLAS thread. The command saves aggregate checkpoints under work/. Use a fresh checkpoint folder after changing the source data.

```bash
sh compile.sh
python run.py --draws 1000 --jobs 12
python verify.py
python replica_inputs.py
python rejection.py
python report.py
python prediction_plot.py
python stability.py
python export.py --averages
python audit.py
python replica_bam.py rating cloze erp eye spr
```

The final command requires R with mgcv and writes per-task checks under work/bam/. Concatenating them in that order gives the single-split check. The published run reused checkpoints for models whose designs were independent of L and refit every model containing L, including SL and lagged and no-frequency fits, with the same seeds. The code above fits the complete corrected design directly. The verification replays the first observed cycle and both cycles of the first draw in every scheme and outcome, including the sensitivity analyses.

## Sequence entropy

The original estimator reshaped the sample and step axes instead of transposing them and sampled with the default top-50 filter while scoring under the full vocabulary. The authors' v2 table corrected these two defects. The remaining distinction is the treatment of end symbols. We use the entropy of exactly five consecutive tokens given the context, unrestricted at every step. Even if an end symbol occurs, the next token is genuinely sampled. The revised [PyTorch scorer](../../../src/measures.py) separates this distribution from the nonempty stopped sequences used for IV. The original data files remain unchanged for archival replication.

The analysis replaces every L column used by the regressions, then constructs both lags by sentence and position. The primary GPT-2 predictor is REPLICA's cached gpt2_cont_entropy_N512_L5_s0_devarda2023. We checked every item against a separate accelerated draw and against the corresponding table in [the discussion 14 revision](https://huggingface.co/datasets/replicaverse/replica-predictors/tree/afe98fd0c56d0afd1d31e83314005c59e5bf050a). For GPT-Neo, we supply the fixed-length draws and use REPLICA's Shannon entropy reduction. All v2 non-L predictors stay fixed.

To regenerate the optional sampling grid on Apple silicon, download tokenizer.json, config.json and model.safetensors from GPT-2 small (607a30d783dfa663caf39e06633721c8d4cfcd7e) and EleutherAI/gpt-neo-125m (21def0189f5705e2521767faed922f1f15e7d7db) into separate directories. Set GPT2 and NEO to those paths. The MLX work used a separate environment with mlx 0.29.3, numpy 1.26.4, torch 2.3.0, transformers 4.40.2, tokenizers 0.19.1 and safetensors. Run fetch.py and build_scores.py in the REPLICA environment. The MLX driver uses full precision, a deterministic stream for each model and item and 512 paths per context. The first 5 and 10 steps also give shorter horizons. Smaller sample sizes use nested subsets. For GPT-2 at five tokens the 512-draw reference comes from the independent cache. Agreement across sample sizes is descriptive. Do not treat the smaller samples as independent replicates.

```bash
python fetch.py
python crosscheck_logits.py --gpt2 "$GPT2" --neo "$NEO"
python entropy_mlx.py --repo ../../.. --gpt2 "$GPT2" --neo "$NEO" --output work/grid --length 15 --fp32
python build_scores.py work/grid
```
