# XGBoost plan review

Reviewed against the uploaded Chapter 3 (methodology) and Chapter 4 (system design). This concerns the planned continuous-target forecasting experiment, not the separate volatility-adjusted classifier/TFT experiment.

| Plan requirement | Implementation |
|---|---|
| Five independent hourly cryptocurrency spot series | Registry for BTC/ETH/XRP/ADA/DOGE with asset-specific starts; required clean and feature input preflight; missing assets are not skipped. |
| Primary 1-hour logarithmic return, secondary 6/24-hour returns and 1/6/24-hour closing prices | Six explicit tasks; labels built from clean prices within contiguous segments, then joined to engineered inputs. |
| Four expanding quarterly validation folds, isolated final year | Fixed planned boundaries, label-completion splitting/purging, separate execution modes. |
| F1/F2/F3 ablation with training-only fitted selection | Primary-task ablation; constant/near-constant and Spearman redundancy filtering and target-association ranking are recomputed per fold. F3 count/configuration are BTC validation choices. |
| BTC-only hyperparameter optimization, shared settings across assets | One seeded 40-total-trial Optuna study per target/horizon (feature configuration is included in the study); separate per-asset fitting. |
| At most 2,000 boosting rounds; 100-round early stopping | Validation-only early stopping; per-asset median best rounds fixed before holdout. |
| Random walk, D1/D2 majority/persistence benchmarks | Zero-return/current-price benchmarks and aligned completed-movement directional baselines; training-only majority classes. |
| MAE, RMSE, skill, binary direction/PT, adjusted direction macro-F1/balanced accuracy | Saved per-asset/task and directional tables; no pooling of raw price-level errors across assets. |
| Quarterly/trend/volatility stability | Fold-local training thresholds during validation; frozen development thresholds during final evaluation; labels excluded from inputs. |
| Statistical testing and uncertainty | Paired absolute-error DM with gap-aware HAC, 2,000-sample/168-hour paired block bootstrap for every asset/target/horizon, declared secondary BH families (including a separate family for D1/PT results). |
| Full primary Holm family | Requires matching forecast-sample fingerprints for other-model rows but does not claim the 30-test family is complete with only five XGBoost results. Final confirmatory interpretation requires all models' holdout results. |
| One fixed-parameter final holdout | Frozen choices and input hashes; exclusive start/completion markers; one development-data fit per asset/task; no holdout early stopping. Partial runs are visible. |
| Reproducibility | Trial histories, selected fold columns/cutoffs, learning curves, dataset hashes, seed, hardware/software/timing metadata, model files, prediction/report files. |
| Existing comparison notebooks | Legacy primary BTC F1/F2/F3 prediction CSV is retained; unrelated notebooks and their selected-feature artifacts are untouched. |

## Intentional implementation choices

- Default `MODE="inspect"` executes no model fitting. Run local `develop`, then `freeze`, then `holdout`. `report` can regenerate saved analyses and learning curves without retraining. Existing development and final runs are not overwritten.
- F3 uses deterministic training-only Spearman target association after the documented redundancy filter. The plan leaves the ranking method open; this avoids reusing the old full-development ranking in earlier folds. This is distinct from the classifier experiment's weighted XGBoost-gain selection.
- Trend threshold is the median absolute training/development EMA24/EMA168 score; volatility cutoffs are the planned 33rd/67th percentiles.
- D2 retains the earlier 0.2% combined-cost research assumption. Finalize that assumption against the simulator before freezing; it is not measured market execution cost.
- Bootstrap blocks stop at gaps and fold boundaries. Directional tables record their common eligible sample counts rather than inventing missing historical returns.

## Verification boundary

Non-training tests use synthetic clean/features, fabricated predictions and model doubles; real `XGBRegressor.fit` is patched to fail if accidentally called. 24 tests cover notebook inspect execution, legacy compatibility, sample fingerprints, freeze/final-run guards and chart rendering as well as the statistical/data logic. Real training, tuning, final dataset coverage and performance are not validated in the cloud. A second report phase or a complete source implementation is not evidence that research experiments have run. The other model families and RL evaluation remain outside this notebook's scope.
