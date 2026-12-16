# Working with the full CIC-IDS2017 (~2M+ rows)

## What the platform does for you
| Problem at ~2M rows | What we do | Where |
|---|---|---|
| Parsing a ~1 GB CSV on every run is slow | Parse **once** into a compressed Parquet copy (chunked, constant memory); later loads take seconds | `data/frame_cache.py` |
| Preprocessing is the slowest step and must be identical for every model | Prepared train/val/test matrices are **cached on disk** per (dataset content, config, seed); every model loads byte-identical data | `data/prepared_store.py` |
| Several full copies of the frame exhaust RAM | Column-by-column cleaning, no float64 copy of the whole frame, float32 after duplicate removal, **batched** transforms | `data/preprocessing.py` |
| Developing on all 2M rows is too slow | **Data budgets**: Quick 200k / Standard 1M / Full. The sample is class-aware: rare attacks are kept whole and the rest sampled at one rate, so the natural benign:attack ratio (and therefore precision/accuracy) is preserved | `class_aware_sample` |
| Some algorithms do not scale | **Tree ensembles, boosting, decision tree, logistic regression train on the full split.** SVM (quadratic) and KNN (prediction cost grows with the stored set) have default caps: train 50k/200k, scoring 100k. Caps are recorded in every experiment and shown in the UI. `no_caps` removes them | `models/traditional/registry.py` |
| Hyperparameter search on millions of rows is infeasible | Search runs on a class-aware subsample of the **training** split (default 200k; SVM 8k, KNN 30k), same budget (candidates x folds) for every model, then the best parameters are refitted on the full training data. Results are cached so interrupted runs do not repeat it | `training/hyperparameter_tuning.py` |
| SMOTE / oversampling would explode the data | Refused with a clear message when the result would exceed a row limit; class weights are the default | `apply_imbalance` |
| Long jobs block the app | Background job runner with progress, logs, cooperative cancel, restart-safe status | `services/job_runner.py` |
| Will it fit in my RAM? | Pre-run RAM estimate in the UI and `scripts/scale_probe.py` to measure your own file | `api/models.py` |
| Disk fills with caches | Deleting a dataset deletes its Parquet, prepared matrices and fitted pipelines (experiment results are kept) | `api/datasets.py` |

## Measured scaling (synthetic CIC-shaped data, 67 numeric features, 1 CPU core, 3 GB RAM container)
| Rows | CSV to Parquet | Preprocess | Peak RAM | LightGBM fit + score |
|---|---|---|---|---|
| 100,000 | 2 s | 1.3 s | 0.71 GB | 9 s |
| 300,000 | 8 s | 4 s | 1.32 GB | 21 s |
| 600,000 | 12 s | 9 s | 2.35 GB | 36 s |

Peak RAM is linear: about **350 MB baseline + 3.4 KB per row**. Linear extrapolation (not measured at that size):

| Budget | Estimated peak RAM |
|---|---|
| 1,000,000 rows | about 3.7 GB |
| 2,000,000 rows | about 7 GB |
| 2,830,743 rows (full MachineLearningCVE) | about 10 GB |

So the full file fits a 16 GB laptop; on 8 GB use the 1M budget. Training time scales with cores: this container had one.
Random Forest on ~1.4M training rows will be the slowest "full split" model (minutes on 8+ cores, much longer on 1-2).

## Recommended workflow
1. Run `python scripts/scale_probe.py --csv <your file> --max-rows 1000000` to see time and RAM on your machine.
2. Upload the CSV (the first experiment converts it to Parquet once).
3. Develop and tune with the **Quick** budget (fast feedback, same code path).
4. Re-run the final comparison on **Standard** or **Full** and report those numbers, stating the budget and the caps in the report (both are stored with every experiment).
5. Keep the seed fixed to compare models; vary it later for the statistics in Phase 7.

## Honest caveats
- Scaling was measured on synthetic data of the real schema's shape, not on your file. Real data has more skew (very large values, many ties), which can change tree depth and therefore time and model size.
- Capping SVM/KNN means their scores are computed on a subsample and are reported as such. They are not directly comparable to the uncapped models without that note.
- Peak RAM in an experiment is the whole server process, not the model alone.
- A running `fit()` cannot be interrupted; cancel takes effect at the next stage or tuning fit.

## Deep-learning notes for large data
- An "epoch" is a rotating sample (`rows_per_epoch`, default 300k, recurrent models 150k), so progress, early stopping and checkpoints stay frequent even with ~1.4M training rows. Over several epochs every training row is used equally.
- The training matrix is shared with the other models (no extra copy unless a feature re-ordering is requested for conv/recurrent models, which makes one permuted copy).
- `train_cap` can cap the rows a deep model ever sees; the autoencoder only ever sees benign rows.
- CPU training of recurrent and CNN-LSTM models on the full feature set is slow; use the Quick budget, a smaller `rows_per_epoch`, or a GPU. Everything is checkpointed each epoch, so a long run can be interrupted and resumed.
