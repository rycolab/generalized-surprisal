# Earlier analysis

The [current analysis](gamm/README.md) uses generalized additive mixed models for every outcome, corrected sequence entropy and REPLICA’s crossed inference. The results below document the earlier linear regressions and GAM sensitivity checks.

# Predicting responses from new participants and new sentences

This reanalysis of [Giulianelli, Opedal and Cotterell (2024)](https://aclanthology.org/2024.findings-emnlp.682/) uses the released v2 language model estimates. It recovers the participant records, fits paired linear and generalized additive models and uses the [Schütt et al. (2023) two-factor bootstrap](https://doi.org/10.7554/eLife.82566). It leaves the 2024 notebooks available for comparison.

**What holds up?** Surprisal has the highest held-out R² among the eight measures for all four reading times with both language models. Each of the eight gains over the frequency-adjusted controls has unadjusted p < 0.05. None survives Holm correction across the 40 primary comparisons per outcome. Of 442 primary comparisons, 37 pass at 0.05, all for cloze or ratings. Probability predicts cloze probability better than surprisal, and the ranking reverses for individual ratings.

### Replacing surprisal

[Reading times](figures/vs_reading.pdf) · [ERPs](figures/vs_erp.pdf) · [Cloze and ratings](figures/vs_judgements.pdf) · [Full data](results/vs_surprisal.csv)

The direct comparison subtracts the held-out R² of controls plus surprisal from the held-out R² of the same controls plus one alternative. For reading times, both preceding values of the measure are replaced too. We subtract within every matched cycle and bootstrap draw before estimating the standard error. This answers a different question from adding a measure to a regression that already includes surprisal. Points to the right of zero favor the alternative. Intervals are pointwise 95% intervals. An interval spanning zero does not establish equivalence.

The 182 paired differences cover seven alternatives, 13 outcomes and two language models. Of these, 48 reverse a comparison already in the primary tables. The other 134 use the same saved fits. For this exploratory analysis we apply Holm correction within each outcome to the union of old and new tests, counting reverse comparisons once. This gives 50 tests per reading-time or ERP outcome, 22 each for ratings and cloze probability, and 32 for cloze entropy. The primary tables retain their original families. The column holm_expanded_all also gives a single correction over all 576 unique tests.

Surprisal leads in all 56 reading-time comparisons. Only the difference from GPT-2 expected next-token information value for right-bounded time passes the expanded within-outcome correction (p = 0.043, joint correction across all 576 tests p = 0.445). Alternatives lead in 19 of 84 ERP comparisons, with no significant difference after correction. The cloze entropy panel compares associations with the observed words. Responsive measures require the target and cannot be computed from the context alone.

### Removing frequency

[Matched reading-time estimates](figures/frequency.pdf) · [Paired changes](results/no_frequency/surprisal_gains.csv) · [All refits](results/no_frequency/contrasts.csv) · [Direct comparisons](results/no_frequency/vs_surprisal.csv)

We remove log frequency at the target and both preceding positions wherever those lags apply. We keep length, position, the original complete cases, participants, seeds, fold assignments and bootstrap draws. Surprisal still ranks first for all eight reading-time and language model combinations. Its gain over the reduced controls passes the same 40-test correction for first-pass time with both models and right-bounded time with GPT-2. These three gains also pass with the expanded 50-test families. None passes a joint correction over the 442 reduced-model comparisons.

The last reading-time panel subtracts the gain with frequency from the gain without it within every cycle and resample. All eight changes are positive. Every pointwise 95% interval for the change includes zero. We apply Holm to those eight paired tests together. A larger gain over weaker controls need not imply a better absolute prediction.

[ERP gains with and without frequency](figures/frequency_erp.pdf) · [ERP replacements without frequency](figures/vs_erp_no_frequency.pdf)

Surprisal ranks first for 5 of 12 ERP and language model combinations with frequency and 6 without it. No gain over controls passes Holm correction in either analysis. When frequency is omitted, GPT-Neo surprisal outperforms sequence entropy and expected sequence IV for N400 in the expanded within-outcome tests (adjusted p = 0.033 and 0.041). Neither comparison passes joint correction over 576 tests.

The paired gain from adding surprisal increases for N400 in both models and LAN in GPT-Neo after Holm correction across the 12 ERP changes. When all 20 changes are corrected together, only GPT-Neo N400 passes (adjusted p = 0.047). The columns holm_task and holm_all in surprisal_gains.csv give these separate and joint adjustments. A change in gain compares two differences. It can be estimated more precisely than either one alone.

### Allowing nonlinear effects

[Reading-time gains](figures/gam_frequency.pdf) · [ERP gains](figures/gam_frequency_erp.pdf) · [All comparisons](results/gam/contrasts.csv) · [Changes in gains](results/gam/surprisal_gains.csv)

We fit Gaussian generalized additive models (GAMs) as a sensitivity analysis. Every term, including each control and each lag, has a separate centered natural cubic spline. We fix six knots at evenly spaced quantiles of each term’s distinct observed values, including the endpoints. We use the full predictor design to fix the bases and penalty scales, without using any responses. We scale each integrated squared second derivative penalty to have smallest positive eigenvalue one relative to the mean basis cross-product. Intercepts and linear directions are unpenalized. Each fit uses a common smoothing parameter for its terms. For each training fold, outcome and model, we minimize generalized cross-validation on training trials over 0.00001, 0.001, 0.1, 10 and 1000, multiplying the penalty by training sample size.

We use the same trials, crossed splits and paired resampling as for OLS. There are 32 cycles on the observed data and two per bootstrap draw. We use 1,000 draws per scheme for reading times and increased the ERP count to 5,000 to check results near the significance threshold. Each outcome and frequency specification has 30 tests across the two language models. These compare each of eight predictors against the controls and each of seven alternatives against surprisal. The columns holm, holm_both and holm_all adjust over those 30, both specifications together (60) and all 600 tests, respectively. We adjust the paired changes in gain as in the linear analysis.

Surprisal ranks first for all eight reading-time combinations [with](figures/gam_vs_reading.pdf) and [without frequency](figures/gam_vs_reading_no_frequency.pdf). No reading-time difference passes correction. For ERPs, surprisal ranks first in four of twelve cases [with](figures/gam_vs_erp.pdf) and six [without frequency](figures/gam_vs_erp_no_frequency.pdf). No predictor reliably improves on the controls in either specification. Without frequency, GPT-Neo surprisal predicts the N400 better than four alternatives at the 30-test threshold. Only the comparison with expected next-token probability passes the 60-test correction (p = 0.024). None passes across all 600 tests. The increase in GPT-Neo surprisal’s N400 gain passes correction over the 12 ERP changes (p = 0.047) and falls short across all 20 changes (p = 0.079).

## Quick verification

Run the commands from the repository root in a fresh environment. The analysis was tested with Python 3.9 and the versions below. It needs neither a GPU nor model weights.

```bash
python3 -m venv .venv-schutt
source .venv-schutt/bin/activate
python -m pip install -r analysis/schutt/requirements.txt
python analysis/schutt/check.py --tables-only
python analysis/schutt/check_gam.py --tables-only
python analysis/schutt/highlights.py
python analysis/schutt/figures.py
python analysis/schutt/tables.py
```

These commands check the statistics in the CSV files, regenerate the twenty figures with embedded STIX serif fonts under [figures](figures/) and write [comparisons.tex](comparisons.tex). The TeX fragment uses the manuscript's GPT model and delta R-squared macros. Copy it into the paper root and the PDFs into the paper's figures/reanalysis directory. The full refit below also checks the participant records and an independent implementation of the regressions.

## Inputs for a full refit

Leave the tracked files in data/psyling and data/texts unchanged. Obtain the norming data from [de Varda et al.](https://github.com/Andrea-de-Varda/prediction-resource) and the reading and EEG archives from [Frank's data links](https://cls.ru.nl/~sfrank/publications.html). The EEG ZIP is about 1 GB. Only stimuli_erp.mat is read. The two ZIP files and the local bootstrap arrays are ignored by Git. Keep the raw response spreadsheets outside this repository.

```bash
git clone https://github.com/Andrea-de-Varda/prediction-resource.git ../prediction-resource
git -C ../prediction-resource checkout --detach 47b7f923a27111da428d3802d9ab52c6db835ba8
mkdir -p data/frank
curl -fL https://cls.ru.nl/~sfrank/readingdata/Data.zip -o data/frank/ucl.zip
curl -fL https://ars.els-cdn.com/content/image/1-s2.0-S0093934X15001182-mmc1.zip -o data/frank/erp.zip
shasum -a 256 -c analysis/schutt/inputs.sha256
```

If the norming repository is already on disk, point the environment variable PREDICTION_RESOURCE to it. Its spelling logs are needed as well as the spreadsheets. Follow the source terms and cite [de Varda et al. (2024)](https://doi.org/10.3758/s13428-023-02261-8), [Frank et al. (2013)](https://doi.org/10.3758/s13428-012-0313-y) and [Frank et al. (2015)](https://doi.org/10.1016/j.bandl.2014.10.006).

```bash
python analysis/schutt/data.py
python analysis/schutt/fit.py
python analysis/schutt/fit.py --no-frequency
python analysis/schutt/frequency.py
python analysis/schutt/check.py
python analysis/schutt/averaging.py
python analysis/schutt/gam.py
python analysis/schutt/check_gam.py
python analysis/schutt/figures.py
python analysis/schutt/tables.py
```

The first fit saves all models, including the single-predictor fits needed for the direct comparisons. The second uses the same sampling scheme for the five primary data groups and writes under results/no_frequency. The frequency script uses both sets of local arrays to calculate the paired changes in surprisal gains for the eight reading-time and twelve ERP combinations.

The GAM check independently solves the penalized regressions on trial rows for six models on an observed and a joint resampled cycle for each design. Use gam.py --report-only to reproduce the tables from the local GAM checkpoints.

The default OLS refit uses six worker processes and 5,000 resamples per scheme. Use --jobs 1 to run on a single worker. A smoke test can use --draws 10 --folder /tmp/schutt-smoke. Small runs may have nonpositive variance estimates and cannot replace the paper tables. The seed is 46103, with separate deterministic streams for each task, resampling scheme and draw. Run with Python assertions enabled.

## What is held out?

* **Ratings, ERPs and reading times.** Partition participants and sentences separately into four groups each. In each of 16 fits, omit both held-out groups from training and score their intersection. Pool the held-out errors over all trials in the cycle. Every observed trial contributes once. All copies of a resampled participant or sentence stay in one fold. This asks about new participants and sentences from comparable populations. Words, prefixes and source novels can recur.
* **Cloze probability and entropy.** The primary analysis predicts a new sentence's distribution of responses from the sampled panel. It holds out sentences and resamples participants within each of eight lists, recomputing the smoothed summaries. A second analysis partitions respondents within lists into disjoint halves. Each half predicts the other on held-out sentences, giving eight fits per cycle. The same 26 of 30 cloze decisions hold in this analysis. Smaller panels change the support and the impact of smoothing.
* **Trial selection.** The released aggregate data have 1,726 items. Filtering punctuation leaves 1,487 targets. All 13 aggregate measures are reproduced before regression exclusions. Missing target frequency removes 21. The reading-time design requires two consecutive usable predecessors in the same sentence, leaving 998 targets from 201 sentences. The v2 table has second-predecessor values at 196 second words caused by negative indexing. We rebuild the lags by sentence ID and position. Eye-tracking durations condition on positive first-pass time. A separate analysis includes skips coded as zero. The ERP mask follows the artifact exclusions used for the Aligned data. The norming spreadsheets have masked identifiers, so a retained row within a list is the participant unit.
* **Model comparison.** B includes the intercept, word length, log SUBTLEX frequency and context length. Reading-time regressions also include both lags of word length, log frequency and each language model predictor. Every contrast uses matched test observations. Held-out R² equals one minus the pooled residual sum of squares divided by the total sum of squares around the cycle mean. Predictions are computed by OLS on training cells. The code pools cross-products for speed. Fixed column rescaling is an invertible change of coordinates with an intercept. The check script expands individual trials, checks group separation and coverage, and verifies four models using direct least squares on an original and a joint bootstrap cycle for each design.

## Which original comparisons still pass?

The [original figure audit](results/original_highlights.csv) records 262 comparisons, matched by outcome, language model, predictor and reference. The six original ERP and reading-time figures show 137 blue bars (72 ERP, 65 reading time). The four cloze and rating captions identify all 22 bars as significant. The original cutoffs vary across figures. We count highlights using their original legends and captions, without reconstructing exact p-values.

The 22 cloze and rating gains survive Holm correction. Of the 137 ERP and reading-time highlights, 108 still have positive point estimates, 11 have unadjusted two-sided p-values below 0.05, and none passes correction. Changes to predictors, trial selection, scoring, cross-validation and inference all contribute to this comparison. The 37 significant results in the full primary table include 15 direct contrasts outside these figures.

The default highlights.py command joins the recorded classifications to the current contrasts. To recreate the classification from the original manuscript source, supply --original-figures followed by the path to its figures/emnlp2024 directory. This audit uses the plotting order, clipped rectangles and color palette of those specific EPS files.

## What averaging changes

The [averaging diagnostic](results/averaging.csv) keeps every training fit and held-out prediction fixed. Within a validation cycle we group test responses by target position and participant fold. All responses in one such cell have the same prediction. We give each cell mean weight equal to its trial count. Subtracting the within-cell sum of squares from both the residual and total sums of squares gives the mean-based R². Within a cycle the change in R² for any model comparison is therefore rescaled by the same ratio of total to between-cell variation.

For example, GPT-2 surprisal's gain over the controls for ratings rises from 0.096 on trials to 0.275 on held-out means. First-pass time goes from 0.0049 to 0.0228. This diagnostic illustrates a change of scoring target. It produces no additional independent observations or hypothesis tests.

## Inference and files

The point estimate is the mean paired difference in R² across 32 partitions of the observed sample. We rerun fitting with two independent partitions in each bootstrap draw. The cross-cycle covariance of the paired differences estimates the variance for each resampling scheme (Schütt et al., Eq. 8). Equation 15 combines participant, sentence and joint variances with finite-sample factors. We bound the estimate below by the larger scaled single-factor variance and apply the unscaled joint cap last. The bounds cross for 3 primary and 27 split-panel contrasts. Reversing the precedence leaves every decision at 0.05 unchanged.

The intervals are pointwise 95% t intervals. The reference degrees of freedom are the smaller of the participant and sentence counts minus one. For norming tasks we conservatively use the smallest list size in place of the participant count for degrees of freedom. Both the variance correction and t approximation are uncertain in sparse designs and for nonlinear distribution summaries. The regressions condition on the supplied language model estimates.

| File under results/ | Contents |
| --- | --- |
| [contrasts.csv](results/contrasts.csv) | 442 primary paired contrasts, 13 outcomes and two language models |
| [vs_surprisal.csv](results/vs_surprisal.csv) | 182 replacements, positive for better performance than surprisal, with in_primary and holm_expanded |
| [no_frequency/](results/no_frequency/) | Matched refits, direct replacements and paired changes in surprisal gains |
| [gam/](results/gam/) | 600 additive model comparisons and 20 paired changes in surprisal gains |
| [cloze_panels.csv](results/cloze_panels.csv) | 30 disjoint-panel comparisons |
| [including_skips.csv](results/including_skips.csv) | 120 eye-tracking comparisons with skips retained |
| [averaging.csv](results/averaging.csv) | Trial and held-out group-mean scores for the same predictions, averaged over 32 cycles |
| agreement.csv, timing.csv | Across-target agreement with the 512-sample estimates and archived mean runtimes |
| sampling_check.csv, scatter.csv, Pearson and Spearman matrices | Single-token match diagnostics, descriptive regressions and signed correlations |
| *.npz (local only) | Per-cycle held-out R² by task, plus model names, counts and list sizes. Draw axes are scheme (participant, sentence, joint), draw, cycle, model and outcome. |

Model codes are S (surprisal), P (probability), I (information value), H (next-token entropy), Q (expected next-token probability), D (expected next-token information value), L (sequence entropy proxy) and V (expected sequence information value). Adjacent codes are fitted together. For example, SD versus SH replaces next-token entropy while retaining surprisal.

The CSV fields r2 and ref_r2 give the two scores. Their difference is delta, with endpoints lo and hi. Variance fields vp, vs and vps give the cross-cycle covariances. The fields raw, floor, variance and rule describe the correction. The p column gives a two-sided unadjusted test. The holm column adjusts within the outcome across both models, with 40 comparisons per ERP or reading-time outcome, 12 for ratings or cloze probability and 18 for cloze entropy. The holm_all column adjusts over each entire file. The p_floor and holm_floor fields use the alternative bound precedence.

The descriptive sampling plots compare the released estimates at different sample sizes. The original simulation resamples are absent from the public grid, and the archived runtime means lack a model label. Agreement with 512 samples is descriptive. The sequence entropy score uses finite paths, can include padding after early termination and suppresses the initial stop event in generation. This analysis does not regenerate language model samples.
