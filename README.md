# Freight Rate Prediction

I started with a simple question: what is a reasonable posted rate for this load, using only information available when I need to quote it?

My final model combines **a smooth distance–weight surface, a regularized route effect, and a small residual correction**. Each component had to improve the comparison before I kept it. The final model has the lowest MAE in the July–August selection period and in the September–October retrospective comparison. It does not win every metric, and the remaining weakness is the market level over time.

**Start here:** [final notebook](notebooks/04_final_submission.ipynb), [assessment report](reports/spotter_report.docx), [validation predictions](validation_predictions.csv), [December predictions](data/december_chart_inputs.csv).

## Run the solution

Python 3.12 was used for the checked reproduction. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux instead: source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python src/train.py --data-dir data --output-dir results/rerun --threads 3
python score.py --predictions results/rerun/validation_predictions.csv --december-predictions results/rerun/data/december_chart_inputs.csv
```

The training command runs all three temporal cuts, the final five models, the additional H1/H2/H3 checks, and the final refits. Use `--skip-hypotheses` to omit only the extra H1/H2/H3 checks. `requirements.txt` gives compatible ranges; `requirements-lock.txt` records the tested scientific stack. Numerical differences across environments are possible.

To validate the committed submission directly:
```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
The supplied scorer checks both files and creates `scorer_results/candidate_december.png`. It does **not** evaluate accuracy against hidden labels. MAE is my model-selection criterion; the assessment instructions do not specify a hidden-label ranking metric.

The five notebooks preserve their **original code cells and saved outputs exactly**. Only explanatory Markdown is translated into English; model identifiers and printed output labels remain as originally recorded. These are the original Colab workflows: open a notebook in Colab, mount Drive when prompted, configure its original path parameters for your data folder, and run the cells in order. The original final notebook has `GENERAR_ARCHIVOS = False`; enable that parameter when you want its submission exports. Its final scorer section separately writes temporary prediction files for the chart.

For a local run, use the `src/train.py` command above. This separate script packages the original model algorithms with portable input/output paths. The scientific stack is pinned; `requirements-notebooks.txt` lists optional notebook tools. Original source links and hashes are preserved in the notebook manifest.

## Data and validation

The development file contains 48,000 labeled loads from January to October 2025. The submission covers 12,000 loads from November–December and 31 rows of a fixed December scenario. `load_id` is used only to join predictions to the template.

| Role | Fit period | Evaluation period |
|---|---|---|
| Stability control | January–April | May–June |
| Selection | January–June | July–August |
| Retrospective comparison | January–August | September–October |
| Final fit | January–October | Unlabeled November–December |

September–October had already informed earlier exploration and variant adoption. It is not a blind test. The final shortlist is ranked on July–August, but both periods belong to the same explored development history. The reported tests and intervals should be read in that context.

I keep the original distances and all extreme rates. I treat negative weights as likely sign errors and use their absolute value; missing weights receive the training median by equipment. This is a modeling assumption, not proof of the original error. I leave out `quote_signal` and `market_index`: their relationships shift, and neither is available in December. Unseen cities use the nearest known city in the supplied coordinate system. I do not invent a November or December seasonal effect from ten months of history.

### What the EDA found

| Issue | Evidence | Decision |
|---|---|---|
| Negative load weights | 292 development rows and 145 validation rows | Treat the sign as a likely manual-entry error and use absolute weight |
| Missing weights | 300 development rows and 165 validation rows | Impute from the outer training block, by equipment with a global fallback |
| Philadelphia coordinate entry | Supplied (39.22317, −72.96710), reused in 1,905 development and 461 validation loads | Retain the supplied coordinates and distances; document the limitation of coordinate-based fallback |
| Unusual distances and rates | 214 development road/haversine ratios above 1.5; 317 rate-per-mile values above $5 and 329 below $1 | Inspect and retain; use robust models rather than assume every extreme is invalid |
| Feature and city shifts | Month-dependent sign changes in `quote_signal`; eight unseen validation cities affect 1,447 loads | Exclude unstable/December-unavailable indicators; use the stated city fallback |

**Why absolute weight:** positive development weights have mean 31,415.36 lb and sample standard deviation 7,994.90 lb; the absolute negative values have mean 31,724.20 lb and standard deviation 8,262.54 lb. Their medians, quantiles and ranges are also broadly similar. Together with the physical meaning of load weight, these moments and the observed overlap of the distributions support a manual sign-entry error as a working assumption. The visual agreement was informally described as convergence; **no formal convergence or distribution-equality test was performed**.

The coordinate issue is a repeated city-level value, not just one isolated load. For example, `TR-000002` uses Philadelphia as its destination. The [U.S. DOT reference](https://www.itskrs.its.dot.gov/node/193502) gives approximately (39.95, −75.16). The model does not replace the supplied route distance with a geographic estimate. Full counts, moments and examples are in [the EDA evidence](results/eda/eda_evidence.json) and [weight summaries](results/eda/weight_moments.csv).

## Final model

1. **Smooth surface:** natural cubic splines in log distance and log weight, Huber fitting and shared equipment, city, weekday and month effects.
2. **Route effect:** an origin–destination residual effect shrunk toward zero, so routes with little history cannot dominate.
3. **Residual correction:** small gradient-boosted trees with absolute loss, using internally cross-fitted residuals and weights based on predicted scale. The correction is clipped to ±0.10 in log, approximately −9.5% to +10.5% in rate.

Month effects are averaged for future months. Cross-fitting takes place inside each training block; it is not rolling temporal cross-validation. The source pipeline prepares features before its internal folds and uses fold-month residual centering. No external comparison-period targets enter the fitted models, but this is not a claim of completely nested preprocessing. Huber in log is robust; it is not exactly a conditional-median estimator.

| Component | Main settings |
|---|---|
| Smooth surface | 5 knots at training quantiles from 5% to 95%; Huber threshold 0.05; ridge 1.0; 25 iterations |
| Route correction | Directional route; shrinkage n / (n + 60); log residuals clipped to ±0.4 before aggregation |
| Residual trees | Absolute-error loss; learning rate 0.04; 180 iterations; 7 leaves; minimum 150 loads per leaf; L2 penalty 10; early stopping off |
| Internal folds | 3 shuffled folds stratified by month; seed 42; prediction-scale weights clipped to [0.25, 4] |
| Inference | Daily losses; 7 HAC lags; 7-day circular bootstrap blocks; 4,000 draws; seed 42 |

## Top-five results recorded in Colab

The tables below preserve the values displayed by the final source notebook. They are not mixed with a later local rerun. Zero printed p-values are reported as `<0.0001`, not as exact zero.

### Point metrics, September–October

| Model | MAE (USD) | RMSE (USD) | WAPE (%) | MdAPE (%) | Bias actual − predicted (USD) | R² |
|---|---|---|---|---|---|---|
| Smooth + route + residual | 96.6475 | 630.7244 | 4.0397 | 1.4766 | 52.2313 | 0.8292 |
| Smooth + route | 96.9807 | 630.7238 | 4.0536 | 1.4980 | 51.9426 | 0.8292 |
| M5 + residual | 97.0072 | 630.6858 | 4.0547 | 1.4841 | 52.1213 | 0.8292 |
| M5 (M4 spline + route) | 97.4718 | 630.7316 | 4.0741 | 1.5157 | 52.1460 | 0.8292 |
| M4 spline + residual | 97.7220 | 630.8571 | 4.0846 | 1.5097 | 52.2045 | 0.8291 |
| Baseline | 229.0966 | 670.6600 | 9.5758 | 6.8014 | -40.9286 | 0.8069 |

### MAE across the three cuts

| Model | May–Jun control | Jul–Aug selection | Sep–Oct comparison |
|---|---|---|---|
| Smooth + route + residual | 195.8440 | 101.6750 | 96.6470 |
| M5 + residual | 195.9660 | 101.9390 | 97.0070 |
| Smooth + route | 195.6810 | 102.0610 | 96.9810 |
| M4 spline + residual | 195.8600 | 102.2740 | 97.7220 |
| M5 (M4 spline + route) | 195.6440 | 102.5210 | 97.4720 |
| Baseline | 206.1840 | 222.7310 | 229.0970 |

### Probabilistic diagnostics, September–October

| Model | Brier | Brier skill | 80% coverage | Mean width (USD) | Pinball q10 | Pinball q90 |
|---|---|---|---|---|---|---|
| Baseline | 0.1788 | 0.0917 | 0.7942 | 692.1419 | 43.0035 | 94.2156 |
| Smooth + route + residual | 0.0370 | 0.8122 | 0.8792 | 156.4837 | 22.8328 | 50.9180 |
| M5 + residual | 0.0372 | 0.8111 | 0.8778 | 156.9256 | 22.9362 | 50.9321 |
| Smooth + route | 0.0370 | 0.8118 | 0.8775 | 157.5558 | 22.9592 | 50.9727 |
| M4 spline + residual | 0.0377 | 0.8086 | 0.8746 | 158.6197 | 23.0530 | 51.0750 |
| M5 (M4 spline + route) | 0.0375 | 0.8097 | 0.8755 | 159.3421 | 23.0647 | 51.0516 |

The binary event is **rate per mile above the January–August training 75th percentile**. The predictive residual distribution comes from July–August out-of-sample log errors and is transferred to the January–August refit. Brier measures this event forecast, not error in the continuous dollar rate. The nominal 80% interval covers about 88%, so it is conservative in this comparison. Transferring residuals between refits does not guarantee future calibration or coverage.

### Final model against each alternative

Delta is final MAE minus alternative MAE; negative favors the final model. Intervals use a circular bootstrap with seven-day blocks. DM uses daily mean loss differences and a Newey–West HAC variance. Holm correction is applied within the source comparison family; it does not account for the complete history of model exploration.

| Period | Alternative | Delta MAE (USD) | 95% block interval | Absolute-loss p, Holm | Squared-loss p, Holm |
|---|---|---|---|---|---|
| Jul–Aug selection | M5 + residual | -0.2639 | [-0.4862, -0.0464] | 0.0190 | 1.0000 |
| Jul–Aug selection | Smooth + route | -0.3854 | [-0.6496, -0.0900] | 0.0157 | 1.0000 |
| Jul–Aug selection | M4 spline + residual | -0.5990 | [-0.8748, -0.3115] | 0.0003 | 1.0000 |
| Jul–Aug selection | M5 (M4 spline + route) | -0.8451 | [-1.1929, -0.5028] | <0.0001 | 0.4891 |
| Sep–Oct comparison | M5 + residual | -0.3597 | [-0.5304, -0.1912] | <0.0001 | 1.0000 |
| Sep–Oct comparison | Smooth + route | -0.3332 | [-0.4826, -0.1852] | <0.0001 | 1.0000 |
| Sep–Oct comparison | M4 spline + residual | -1.0745 | [-1.3128, -0.8285] | <0.0001 | 1.0000 |
| Sep–Oct comparison | M5 (M4 spline + route) | -0.8243 | [-1.0285, -0.6037] | <0.0001 | 1.0000 |

Full DM statistics, unadjusted p-values, squared-loss comparisons and all-pair comparisons are in [the reproduced tables](results/winner_vs_alternatives.csv) and [all pairwise DM results](results/all_pairwise_DM.csv). The [recorded comparison table](results/recorded_colab_pairwise.csv) retains the Colab values.

### Why I kept this model

It wins MAE and WAPE in the relevant comparison, is competitive in MdAPE, and has the best or jointly best rounded Brier and the narrowest intervals with the lowest pinball losses in the recorded top five. It leads across distance terciles and in Dry Van and Reefer; Smooth + route is slightly better for Flatbed. WAPE has the same ranking as MAE on the same positive-target sample, so it is not independent evidence of a second win.

RMSE and R² barely separate the models. M5 + residual has a slightly lower recorded RMSE, and squared-loss DM does not establish a difference among the final five. These metrics remain useful diagnostics for tail risk, even though MAE drives my selection. The positive actual-minus-predicted bias is shared, and May–June remains difficult for everyone. I do not treat those weaknesses as solved.

H2, the hierarchical route alternative, is the closest additional challenger in September–October: recorded delta MAE about +0.03, interval [−0.21, +0.26], Holm p about 0.88. This is insufficient evidence of a difference, not proof of equivalence. It is worse in the selection cut and adds another shrinkage layer and parameter. H3, the average of the two leading models, is about +0.105 worse in September–October, with interval approximately [+0.02, +0.20] and Holm p about 0.035. Neither meets the replacement rule. The [additional-hypothesis rerun](results/additional_hypotheses_tests.csv) is included rather than silently dropping these trials.

## Reproduction and submission checks

| fold | model | MAE | RMSE | WAPE_pct | MdAPE_pct | Bias_actual_minus_predicted | R2 |
|---|---|---|---|---|---|---|---|
| Sep-Oct comparison | Smooth + route + residual | 96.658792 | 630.736948 | 4.040159 | 1.471868 | 52.230860 | 0.829173 |
| Sep-Oct comparison | M5 + residual | 96.970290 | 630.702992 | 4.053179 | 1.485756 | 52.163450 | 0.829191 |
| Sep-Oct comparison | Smooth + route | 96.980657 | 630.723804 | 4.053612 | 1.497950 | 51.942577 | 0.829180 |
| Sep-Oct comparison | M5 (M4 spline + route) | 97.471819 | 630.731630 | 4.074142 | 1.515683 | 52.146028 | 0.829175 |
| Sep-Oct comparison | M4 spline + residual | 97.711328 | 630.868173 | 4.084153 | 1.524161 | 52.231306 | 0.829101 |
| Sep-Oct comparison | Baseline | 229.096573 | 670.659955 | 9.575814 | 6.801435 | -40.928573 | 0.806863 |

This table is the local reproduction in the pinned environment. Boosted-tree results move slightly from the saved Colab run; the model-selection conclusion is unchanged. [Execution metadata](results/final_evidence.json) records package versions, split sizes, checks and model statistics. The committed CSVs come from this checked reproduction; the report preserves the recorded Colab results and identifies the distinction.

The complete local pipeline, including all additional hypotheses and the supplied scorer, was executed successfully. An independent check recomputed all six point metrics from the serialized comparison predictions. The five translated notebooks were checked cell by cell against their sources: code, comments, strings, paths and saved outputs are unchanged.

The submitted file has exactly 12,000 unique IDs in template order and the columns `load_id,predicted_rate`. December has all 31 dates, its original seven columns and unchanged fixed inputs. All rates are finite and positive. Rates are rounded to cents only when exporting. `data/december_chart_inputs_template.csv` preserves the empty input template; `data/december_chart_inputs.csv` contains the final predictions.

## December scenario

![December predicted load rate](scorer_results/candidate_december.png)

Lexington to Fort Wayne, 360 miles, Dry Van and 32,000 lb; only the date changes. The repeating pattern comes from weekday effects, not an estimated Christmas premium. The supplied Colab chart is also preserved [unchanged](reports/candidate_december_supplied.png) and included in the Word report. The image above is regenerated by the unchanged scorer using the committed predictions.

## Repository history

The commits reconstruct the requested notebook milestones now; they do not pretend to be the original historical editing timestamps.

```mermaid
flowchart LR
  A["EDA baseline · eda-baseline tag"] --> B["Main experimental line · l1"]
  A --> C["Complementary experiments · l2"]
  B --> D["Top-five integration · integration"]
  C --> D
  D --> E["Final evaluation and submission · final and main"]
```

`l1` and `l2` both start from the initial main commit. `integration` is a real two-parent merge. `final` extends it; `main` is fast-forwarded to the final submission so the default repository page shows the finished work. The `eda-baseline` tag keeps the initial entry accessible.

| Milestone | Notebook |
|---|---|
| Initial main | [EDA and baselines](notebooks/00_eda_baseline.ipynb) |
| l1 | [Main experimental line](notebooks/01_line_l1.ipynb) |
| l2 | [Complementary experiments](notebooks/02_line_l2.ipynb) |
| integration | [Top-five integration](notebooks/03_integration.ipynb) |
| final / main | [Final evaluation and submission](notebooks/04_final_submission.ipynb) |

Original Colab links and source SHA-256 hashes are in [the source manifest](notebooks/source_manifest.json). The final scorer was recovered unchanged from cell 51 of the supplied final notebook. No new scoring formula was invented. The assessment also requests a Loom walkthrough; video is outside this repository delivery.

## Report source

The [Word report](reports/spotter_report.docx) and [PDF preview](reports/spotter_report.pdf) include the EDA anomalies, validation design, top-five comparisons and the supplied December image. To rebuild the Word file, install `requirements-report.txt` and run:

```bash
python scripts/build_report.py --image reports/candidate_december_supplied.png --output reports/spotter_report.docx
```

The report generator preserves the recorded Colab evidence explicitly; it does not silently replace those figures with a new run. New calculations are exported by `src/train.py` into the selected results directory.
