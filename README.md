# IDS Research Platform

**Which network intrusion detector raises the fewest false alarms, and which still catches attacks it has never seen?**

An M.Tech minor project in network security: a local web app that trains, tests and compares 15 intrusion detectors on two public datasets.

![The home page of the IDS Research Platform: the research question, what the project does, and the key results read live from the experiment files](docs/screenshots/home-page.png)

## The idea

An intrusion detection system watches network traffic and raises an alarm when something looks like an attack. Many
published detectors score close to perfect on paper. In practice, two things go wrong. They raise so many false alarms
that analysts stop trusting them, and they miss attacks that are new to them.

Think of a smoke alarm. One that goes off every time you make toast gets unplugged, however good it is at spotting fire.
And one that only knows the smell of burning wood is no help against an electrical fire.

This project measures both problems, on the same data and in the same way for every detector:

1. **Train fairly.** Every detector gets exactly the same cleaned data and the same split into training, tuning and test
   traffic.
2. **Cap the false alarms.** Besides each detector's own default setting, its alarm threshold is also set so that only 1
   in 100 (or 1 in 1,000) normal connections would raise an alarm, and we count how many attacks it still catches.
3. **Hide an attack type.** A detector is trained with one kind of attack removed completely, then tested on exactly
   that kind: a stand-in for a brand-new ("zero-day") attack.
4. **Switch networks.** A detector trained on one dataset is tested on the other, which was recorded on a different
   network years apart.

## Results at a glance

<!-- results:headline -->
| Dataset | Best overall score (F1) | Attacks caught when only 1 in 100 normal flows may raise an alarm | False alarms at the models' own default settings |
|:---|---:|---:|---:|
| UNSW-NB15 training set | **0.9429** (XGBoost) | **77.64%** (XGBoost) | 7.15% to 16.76% |
| CIC-IDS2017 (all days) | **0.9961** (LightGBM) | **99.97%** (XGBoost) | 0.11% to 7.32% |
<!-- /results:headline -->

At their default settings, the supervised detectors flag a noticeable share of normal UNSW-NB15 traffic (last column).
Capping false alarms at 1 in 100 costs them a large part of the attacks they catch. CIC-IDS2017 turns out to be much
easier: the best models keep almost everything.

<!-- results:headline_unseen -->
| Dataset | Never-seen attacks still caught (best average) | How it was tested |
|:---|---:|:---|
| UNSW-NB15 training set | **89.17%** (Logistic Regression) | 9 attack types, one hidden at a time |
| CIC-IDS2017 (all days) | **34.89%** (Logistic Regression) | 7 attack types, one hidden at a time |
<!-- /results:headline_unseen -->

"Never-seen attacks still caught" is the share of the hidden attack type that the detector still flagged, averaged over
all the attack types it was tested on. Hiding an attack type hurts far more on CIC-IDS2017 than on UNSW-NB15, even
though CIC-IDS2017 is the easier dataset when every attack type is known. Full tables are in the second part of this page.

![Bar chart: the share of attacks each detector catches on UNSW-NB15 when at most 1 in 100 normal connections may raise an alarm; XGBoost is highest](docs/screenshots/attacks-caught-at-1pct-false-alarms.png)

## What you can do

- **Watch the live demo**: pick a real connection from the test data (one no model was trained on), and see all 15
  detectors judge it side by side, with each one's score and alarm threshold.
- **Read the results**: five charts covering overall score, recall at 1% false alarms, withheld categories,
  network transfer and hybrid detection, and a detailed table you can filter and sort.
- **Run your own experiments** in the Research lab: upload a dataset, pick models, start training, follow it live, and
  run the never-seen-attack and switch-network tests.
- **Explore the Research lab** to compare hybrid decisions, inspect the paired tree benchmarks and view TreeSHAP
  explanations. *Reports* downloads recorded results in CSV or PDF for all runs or a single experiment type.
- **Open the raw results**: every run is a readable JSON file in `results/`, plus one spreadsheet, `results/summary.csv`.

## Quick start

You need [Python](https://www.python.org/downloads/) 3.10 or newer and [Git](https://git-scm.com/downloads). Nothing
else: no database, no Node.js, and no dataset download to look at the results.

```bash
git clone -b v2 https://github.com/SumukhMahendrakar/ids-models.git
cd ids-models
```

Then start it. On Windows:

```bash
run.bat
```

On macOS or Linux:

```bash
./run.sh
```

The first run creates a private Python environment in `backend/.venv` and installs the packages, which takes a few
minutes. After that it starts at once and works offline. Your browser opens at **http://127.0.0.1:8000**. If port 8000
is taken, the next free port is used and printed in the terminal. Press `Ctrl+C` in the terminal to stop.

The trained models and all results come with the repository, so the site, the charts and the live demo work right away.

![The live demo: a UNSW-NB15 test connection that is an Exploits attack, with each detector's attack probability, its alarm threshold at a 1% false-alarm budget, and whether it raised the alarm](docs/screenshots/live-demo.png)

**Using the live demo:** choose a dataset and a kind of traffic on the left, then press *Try a random example*. On the
right, each detector shows its score, its alarm threshold, and whether it was right.

---

<details>
<summary><strong>For the technically curious</strong></summary>

Optional reading: how the platform works, how the detectors were evaluated, and how to reproduce every number.

### How it works

```mermaid
flowchart LR
    A[Raw CSV<br/>UNSW-NB15 / CIC-IDS2017] --> B[Label mapping<br/>to standard categories]
    B --> C[Cleaning<br/>duplicates, inf, invalid negatives]
    C --> D[Stratified split<br/>70 / 10 / 20, seed 42]
    D --> E[Pipeline fitted on train only<br/>impute, one-hot, scale]
    E --> F[Training + tuning<br/>15 detectors]
    F --> G[Thresholds from validation<br/>default, 1% and 0.1% FPR]
    G --> H[Test-set evaluation<br/>results/experiments/*.json]
    H --> I[Website, API<br/>and summary.csv]
```

<details>
<summary><b>Data and preprocessing</b></summary>

**Datasets.** UNSW-NB15 (its official training partition) and CIC-IDS2017 (all eight capture days joined in file-name
order, header kept once). CIC-IDS2017 is used through a class-aware sample of 1,000,000 rows, which keeps the rare attack
types while fitting in the training machine's memory.

<!-- results:datasets -->
| Dataset | Rows in file | Row budget | Duplicates removed | After cleaning | Features | Train | Validation | Test | Seed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UNSW-NB15 training set | 175,341 | all | 67,601 | 107,740 | 60 | 75,418 | 10,774 | 21,548 | 42 |
| CIC-IDS2017 (all days) | 2,830,743 | 1,000,000 | 178,801 | 821,200 | 69 | 574,840 | 82,120 | 164,240 | 42 |
<!-- /results:datasets -->

**Labels.** Each dataset's labels are mapped explicitly onto standard categories (for example, CIC-IDS2017's four DoS
tools become *DoS*, its three web attacks become *WebAttack*). Every row is then *benign* or *attack* for the binary task.
An unmapped label stops the run instead of being guessed.

**Cleaning** (applied before splitting, stateless):
- exact duplicate rows removed;
- infinite values and impossible negative values (for example, a negative duration) set to missing;
- port columns excluded, so a model cannot learn "port 80 = benign" shortcuts.

The number of conflicting rows (same features, different labels) is recorded in each run.

**Split.** Stratified 70% train / 10% validation / 20% test, seed 42. The test split is never used for fitting,
tuning, early stopping or threshold choice.

**Fitted pipeline** (fitted on the training split only, then applied to validation and test):
- median imputation;
- one-hot encoding of categorical columns (UNSW-NB15's `proto`, `service`, `state`);
- standard scaling.

No feature selection was used for these results. Class imbalance is handled with class weights rather than resampling,
so the test distribution stays real. The fitted pipeline is saved next to the models (`results/pipelines/`).

</details>

<details>
<summary><b>The 15 detectors</b></summary>

| Family | Detector | Trained on | Main settings |
|:---|:---|:---|:---|
| Classic ML | Random Forest | all training rows | search: 50–250 trees, depth 10–40, min leaf 1–5 |
| Classic ML | XGBoost | all training rows | search: 100–400 trees, learning rate 0.03–0.3, depth 4–11 |
| Classic ML | LightGBM | all training rows | search: 100–400 trees, learning rate 0.03–0.3, 15–127 leaves |
| Classic ML | SVM (RBF kernel) | up to 50,000 rows | search: C 0.1–100, gamma 0.001–1 |
| Classic ML | k-Nearest Neighbours | up to 200,000 reference rows | search: k 3–25, uniform or distance weights, L1 or L2 |
| Classic ML | Decision Tree | all training rows | search: depth 5–40, min leaf 1–20, gini or entropy |
| Classic ML | Logistic Regression | all training rows | search: C 0.001–100 |
| Deep learning | MLP | all training rows | dense 256-128-64, batch norm, dropout 0.2 |
| Deep learning | 1D-CNN | all training rows | Conv1d blocks 32, 64 (kernel 3), dense head 64 |
| Deep learning | LSTM | all training rows | features read as a sequence of 8-feature steps, hidden 64 |
| Deep learning | GRU | all training rows | as LSTM, with a GRU cell |
| Deep learning | CNN-LSTM | all training rows | convolution blocks, then an LSTM, then a dense head |
| Anomaly (deep) | Autoencoder | **benign rows only** | encoder 64-32, latent 16, mirrored decoder |
| Anomaly | Isolation Forest | **benign rows only** | 200 trees, 256 samples per tree |
| Anomaly | One-Class SVM (RBF) | up to 20,000 **benign** rows | nu 0.01 |

**Tuning.**
- Classic models: randomised search over the ranges above, 8 candidates × 3-fold stratified CV, scored on F1, on at
  most 100,000 training rows.
- Deep models including the autoencoder use 8 random candidates (layer sizes, learning rate, dropout and so on), each
  trained for 3 epochs and scored on a holdout from the training split.
- The final model is then trained with the best settings: Adam, batch 512, at most 30 epochs of 300,000 rows each,
  early stopping on validation loss (patience 5), learning rate halved on plateaus, gradient clipping 1.0.
- Deep models train on the GPU when one is available.

**Anomaly detectors** fit their parameters on benign training rows. The baseline autoencoder search uses
labelled examples in an internal training holdout to rank candidates by ROC-AUC. The default alarm threshold
uses the 99th percentile of benign validation scores.

</details>

<details>
<summary><b>Thresholds and inference</b></summary>

Every detector produces a score: an attack probability for the supervised models, a decision margin for the SVM, and an
anomaly score for the others. Three operating points are evaluated:

- **default**: probability ≥ 0.5, or margin ≥ 0 (the detector's own boundary);
- **1% FPR** and **0.1% FPR**: the threshold is chosen on the *validation* split so that at most that share of benign
  rows would alarm, and then the test split is scored with it. The achieved test FPR is stored next to the result.

When no finite threshold reaches the target (the scores are too tied, as with an unpruned decision tree), the result
is left empty with the reason, never approximated.

**Inference** (the live demo, `POST /api/site/demo`):
1. At start-up, the newest baseline model of every algorithm is loaded once, in the background.
2. A test row is scored by all of them.
3. Each verdict uses the stored thresholds of that run.
4. The row's features are shown in their original units, by inverting the scaler and decoding the one-hot columns.

</details>

### Evaluation

Each detector's numbers come from its test split: traffic it never trained, tuned or calibrated on. Metrics: F1,
precision, recall (share of attacks caught), false-alarm rate (FPR: share of benign rows flagged), ROC-AUC and PR-AUC,
and recall at a fixed 1% and 0.1% FPR. **Bold** marks the best value in each column. These tables compare the 15
baselines; the project's own hybrid detector has its own section below.

Values are never rounded in a model's favour. Scores are cut to the digits shown, and false-alarm rates, times and
sizes are rounded up. They can therefore differ from the website in the last digit, because the website rounds.

<details open>
<summary><b>UNSW-NB15: all detectors</b></summary>

<!-- results:closed_unsw -->
| Model | Family | F1 | Precision | Recall | False alarms (default) | Recall @ 1% FPR | Recall @ 0.1% FPR | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | Classic ML | 0.937 | 0.918 | 0.957 | 9.17% | 75.4% | **59.2%** | 0.986 | 0.986 |
| XGBoost | Classic ML | **0.942** | 0.934 | 0.951 | 7.15% | **77.6%** | 54.9% | **0.988** | **0.988** |
| LightGBM | Classic ML | **0.942** | 0.933 | 0.951 | 7.34% | 77.3% | 50.5% | **0.988** | **0.988** |
| SVM (RBF) | Classic ML | 0.920 | 0.866 | **0.982** | 16.32% | 62.3% | 28.0% | 0.976 | 0.976 |
| k-NN | Classic ML | 0.923 | 0.900 | 0.948 | 11.35% | 64.4% | – | 0.976 | 0.973 |
| Decision Tree | Classic ML | 0.925 | 0.919 | 0.931 | 8.76% | – | – | 0.976 | 0.969 |
| Logistic Regression | Classic ML | 0.915 | 0.862 | 0.976 | 16.76% | 54.7% | 40.8% | 0.970 | 0.968 |
| MLP | Deep learning | 0.927 | 0.921 | 0.933 | 8.58% | 70.0% | 32.1% | 0.983 | 0.983 |
| 1D-CNN | Deep learning | 0.928 | 0.920 | 0.937 | 8.75% | 69.6% | 39.4% | 0.983 | 0.983 |
| LSTM | Deep learning | 0.925 | 0.895 | 0.957 | 11.99% | 67.3% | 34.6% | 0.981 | 0.981 |
| GRU | Deep learning | 0.925 | 0.923 | 0.927 | 8.26% | 69.4% | 29.2% | 0.982 | 0.983 |
| CNN-LSTM | Deep learning | 0.924 | 0.926 | 0.922 | 7.93% | 68.7% | 36.4% | 0.982 | 0.982 |
| Autoencoder | Deep learning | 0.405 | **0.963** | 0.256 | **1.06%** | 25.4% | 9.7% | 0.806 | 0.846 |
| Isolation Forest | Anomaly detection | 0.099 | 0.839 | 0.052 | 1.09% | 5.2% | 0.4% | 0.763 | 0.744 |
| One-Class SVM | Anomaly detection | 0.186 | 0.913 | 0.103 | **1.06%** | 10.3% | 3.4% | 0.570 | 0.598 |
<!-- /results:closed_unsw -->

</details>

<details>
<summary><b>CIC-IDS2017: all detectors</b></summary>

<!-- results:closed_cic -->
| Model | Family | F1 | Precision | Recall | False alarms (default) | Recall @ 1% FPR | Recall @ 0.1% FPR | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | Classic ML | 0.992 | 0.991 | 0.993 | 0.15% | **99.9%** | 99.0% | **0.999** | **0.999** |
| XGBoost | Classic ML | **0.996** | 0.993 | **0.998** | **0.11%** | **99.9%** | **99.8%** | **0.999** | **0.999** |
| LightGBM | Classic ML | **0.996** | **0.994** | **0.998** | **0.11%** | **99.9%** | 99.7% | **0.999** | **0.999** |
| SVM (RBF)² | Classic ML | 0.909 | 0.843 | 0.986 | 3.21% | 90.5% | 61.1% | 0.994 | 0.972 |
| k-NN² | Classic ML | 0.988 | 0.990 | 0.986 | 0.17% | 99.2% | 98.2% | 0.995 | 0.990 |
| Decision Tree | Classic ML | 0.994 | 0.992 | 0.997 | 0.14% | 99.7% | 99.5% | 0.998 | 0.994 |
| Logistic Regression | Classic ML | 0.803 | 0.694 | 0.952 | 7.32% | 82.1% | 65.5% | 0.989 | 0.956 |
| MLP | Deep learning | 0.929 | 0.911 | 0.949 | 1.61% | 94.3% | 89.7% | 0.997 | 0.990 |
| 1D-CNN | Deep learning | 0.947 | 0.924 | 0.972 | 1.39% | 96.7% | 91.0% | 0.998 | 0.993 |
| LSTM | Deep learning | 0.931 | 0.885 | 0.981 | 2.22% | 95.4% | 90.9% | 0.998 | 0.992 |
| GRU | Deep learning | 0.920 | 0.874 | 0.971 | 2.44% | 92.9% | 85.5% | 0.997 | 0.987 |
| CNN-LSTM | Deep learning | 0.934 | 0.916 | 0.952 | 1.51% | 92.4% | 89.5% | 0.997 | 0.989 |
| Autoencoder | Deep learning | 0.747 | 0.919 | 0.629 | 0.97% | 62.9% | 27.5% | 0.914 | 0.788 |
| Isolation Forest | Anomaly detection | 0.362 | 0.797 | 0.234 | 1.05% | 23.4% | 0.0% | 0.876 | 0.584 |
| One-Class SVM | Anomaly detection | 0.717 | 0.915 | 0.589 | 0.96% | 58.9% | 10.0% | 0.877 | 0.733 |

² Scored on a fixed-seed, class-aware sample of 100,000 of the 164,240 test rows, because its prediction cost grows with the data (see Limitations).
<!-- /results:closed_cic -->

</details>

**Attacks never seen in training (leave-one-attack-out).** For each attack type, the model is retrained with every row
of that type removed from training and validation, and those rows are added to the test set. The cell is the share of
that hidden type the model still flags at its default threshold. Five supervised and three anomaly detectors were
tested, without tuning, so that every fold uses identical settings. A `*` marks fewer than 30 hidden rows.

![Heat map of the share of each hidden attack type that each detector still catches on UNSW-NB15](docs/screenshots/unseen-attacks-heatmap.png)

<details>
<summary><b>UNSW-NB15: never-seen attack types</b></summary>

<!-- results:loaco_unsw -->
| Model | Generic | Exploits | Fuzzers | DoS | Reconnaissance | Analysis | Backdoor | Shellcode | Worms | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 66% | 93% | 58% | 96% | 99% | 94% | 97% | 98% | 98% | **89.1%** |
| Random Forest | 99% | 98% | 20% | 99% | 98% | 82% | 100% | 99% | 100% | **88.7%** |
| LightGBM | 99% | 97% | 17% | 99% | 98% | 81% | 99% | 98% | 100% | **88.0%** |
| XGBoost | 99% | 97% | 18% | 99% | 98% | 81% | 100% | 98% | 100% | **88.0%** |
| MLP | 75% | 96% | 29% | 98% | 98% | 82% | 99% | 98% | 99% | **86.5%** |
| Autoencoder | 83% | 31% | 8% | 21% | 8% | 19% | 24% | 3% | 22% | **24.7%** |
| One-Class SVM | 75% | 7% | 6% | 9% | 3% | 7% | 6% | 2% | 18% | **15.2%** |
| Isolation Forest | 57% | 0% | 2% | 1% | 0% | 0% | 0% | 0% | 3% | **7.4%** |
<!-- /results:loaco_unsw -->

</details>

<details>
<summary><b>CIC-IDS2017: never-seen attack types</b></summary>

CIC-IDS2017's Heartbleed type is left out: it has too few rows to hold out.

<!-- results:loaco_cic -->
| Model | DoS | PortScan | DDoS | BruteForce | WebAttack | Botnet | Infiltration | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 61% | 35% | 75% | 0% | 0% | 34% | 36% | **34.8%** |
| Autoencoder | 78% | 10% | 44% | 0% | 0% | 3% | 58% | **28.0%** |
| One-Class SVM | 78% | 5% | 50% | 0% | 0% | 3% | 52% | **27.4%** |
| LightGBM | 20% | 11% | 63% | 0% | 76% | 0% | 0% | **24.7%** |
| XGBoost | 5% | 14% | 62% | 0% | 67% | 0% | 0% | **21.4%** |
| MLP | 54% | 9% | 59% | 0% | 0% | 0% | 2% | **18.1%** |
| Random Forest | 1% | 7% | 63% | 0% | 51% | 0% | 0% | **17.7%** |
| Isolation Forest | 38% | 0% | 9% | 0% | 0% | 0% | 41% | **12.7%** |
<!-- /results:loaco_cic -->

</details>

**Another network (cross-dataset).** The detector is trained on one dataset and tested on the other, using only the
13 flow measurements both datasets share (durations, packet and byte counts and their rates). Nothing is fitted on the
second dataset.

<details>
<summary><b>Cross-dataset results</b></summary>

<!-- results:cross -->
| Model | Trained on → tested on | F1 on its own test set | F1 on the other dataset | Attacks caught (other) | False alarms (other) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Random Forest | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.913 | 0.271 | 76.1% | 76.68% |
| Random Forest | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.968 | 0.000 | 0.0% | 0.00% |
| XGBoost | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.914 | 0.287 | 73.3% | 67.33% |
| XGBoost | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.967 | 0.000 | 0.0% | 0.01% |
| LightGBM | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.914 | 0.246 | 58.9% | 63.74% |
| LightGBM | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.968 | 0.001 | 0.0% | 0.00% |
| Logistic Regression | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.734 | 0.300 | 98.3% | 91.17% |
| Logistic Regression | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.858 | 0.103 | 5.4% | 0.87% |
| MLP | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.901 | 0.180 | 31.2% | 43.02% |
| MLP | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.897 | 0.057 | 2.9% | 0.42% |
| Autoencoder | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.173 | 0.510 | 77.7% | 25.27% |
| Autoencoder | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.299 | 0.206 | 11.9% | 3.73% |
| Isolation Forest | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.073 | 0.117 | 7.0% | 2.69% |
| Isolation Forest | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.002 | 0.168 | 9.6% | 5.04% |
| One-Class SVM | UNSW-NB15 training set → CIC-IDS2017 (all days) | 0.169 | 0.425 | 81.8% | 42.36% |
| One-Class SVM | CIC-IDS2017 (all days) → UNSW-NB15 training set | 0.402 | 0.246 | 15.0% | 6.03% |
<!-- /results:cross -->

</details>

#### Where the detectors fall short, and why

- **False alarms at default settings.** The supervised models are trained to balance precision and recall on F1, so
  their default threshold sits where false alarms are still frequent. Only the 1% and 0.1% FPR columns show what they
  can do under a realistic alarm budget.
- **Anomaly detectors catch few attacks.** Learning only benign traffic means they cannot tell an unusual but harmless
  connection from an attack. Their default threshold is set for about 1% false alarms by design, so their recall is low.
- **Never-seen attacks.** A supervised model only catches a hidden attack type when it resembles a type it did learn.
  The per-type tables show which types are caught and which are not.
- **Another network.** Two datasets recorded on different networks years apart share only a few measurements, and
  their benign traffic differs too.

### The hybrid detector (Phase 6)

The hybrid pairs one supervised model with one benign-only anomaly detector, both already trained on the same split
(nothing is retrained). Both scores are put on one scale: the share of normal validation traffic that scores lower.
A fusion rule then gives every flow one of four verdicts:
- **malicious:** the supervised model is confident it is an attack;
- **suspicious:** the supervised model is unsure and the anomaly score is high;
- **unknown anomalous candidate:** the supervised model says normal, but the anomaly score is very high;
- **benign:** everything else.

Suspicious and unknown flows raise an alarm, but they are reported as candidates, not confirmed attacks. Three other
fusion rules are compared:
- **confidence escalation:** the anomaly detector is asked only about flows the supervised model is unsure of;
- **anomaly override:** a very high anomaly score always raises an alarm;
- **weighted score:** the average of the two scaled scores.

**Calibration** uses validation data only: the 1% false-alarm budget is split evenly between the two parts. Validation
cannot contain the hidden attack types, so an optimiser would always give the whole budget to the supervised model.
The supervised model and the anomaly detector of the pair were chosen before any test data was seen: the best
validation F1 and the best validation ROC-AUC on the baseline split. All 15 pairs are evaluated and stored with each
record.

Each row is evaluated on the same test rows; "alone" rows get the whole 1% budget. **Bold** marks the best value in
each column.

**UNSW-NB15**

<!-- results:hybrid_unsw -->
| Detector | F1 | Attacks caught | False alarms | Unseen attacks caught (mean of 9 folds) | False alarms (hidden-type runs) | F1 on CIC-IDS2017 (all days) | False alarms on CIC-IDS2017 (all days) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost alone | **0.8705** | **77.65%** | 0.81% | **71.27%** | 0.85% | 0.1981 | 46.63% |
| Autoencoder alone | 0.4031 | 25.48% | 1.05% | 24.66% | 1.21% | **0.5103** | 25.27% |
| **Hybrid, rule-based (ours)** | 0.8427 | 73.24% | 0.61% | 70.19% | 0.69% | 0.3422 | 51.46% |
| Hybrid, confidence escalation | 0.8437 | 73.34% | **0.56%** | 70.52% | **0.57%** | 0.3336 | 48.54% |
| Hybrid, anomaly override | 0.8422 | 73.37% | 0.92% | 70.88% | 0.90% | 0.3352 | 54.49% |
| Hybrid, weighted score | 0.6993 | 54.21% | 0.89% | 62.60% | 0.93% | 0.4807 | **22.91%** |

The hybrid scores 21,548 test flows in 0.03 s (1.37 µs per flow, batch, CUDA), both models and the fusion included.
<!-- /results:hybrid_unsw -->

**CIC-IDS2017** (sampled, as above)

<!-- results:hybrid_cic -->
| Detector | F1 | Attacks caught | False alarms | Unseen attacks caught (mean of 7 folds) | False alarms (hidden-type runs) | F1 on UNSW-NB15 training set | False alarms on UNSW-NB15 training set |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LightGBM alone | 0.9739 | **99.97%** | 0.93% | 43.06% | 0.95% | 0.0009 | **0.00%** |
| Autoencoder alone | 0.7477 | 62.92% | 0.94% | 28.00% | 0.94% | 0.2044 | 3.65% |
| **Hybrid, rule-based (ours)** | 0.9801 | 99.96% | 0.71% | 47.32% | 0.71% | 0.1083 | 1.17% |
| Hybrid, confidence escalation | **0.9815** | 99.96% | **0.65%** | 46.99% | **0.66%** | 0.1634 | 1.75% |
| Hybrid, anomaly override | 0.9742 | 99.96% | 0.92% | **48.22%** | 0.92% | 0.1866 | 2.76% |
| Hybrid, weighted score | 0.8448 | 77.20% | 0.97% | 32.08% | 0.95% | **0.2281** | 5.98% |

The hybrid scores 164,240 test flows in 0.53 s (3.21 µs per flow, batch, CUDA), both models and the fusion included.
<!-- /results:hybrid_cic -->

**What this shows.** On CIC-IDS2017, where unseen attack types are hardest, the hybrid catches more of them than the
supervised model alone at the same false-alarm budget. On UNSW-NB15 the anomaly detector is weak, and the hybrid
does not beat the supervised model alone. The hybrid helps only as much as its anomaly detector separates new attacks
from normal traffic. On the other dataset the hybrid fails just as the single models do: its anomaly detector
learned the normal traffic of one network, not of the other.

Re-run it with `backend\scripts\run_hybrid.py`. It needs the prepared splits in `cache/`, so it works only on the
machine that trained the models.

The *Hybrid detector* page in the Research lab includes both transfer directions, every withheld category,
decision counts, batch timings and all model pairs at the headline operating point. The Training monitor
opens the same detail view for hybrid records.

### Paired closed-set benchmarks (Phase 7)

We repeated XGBoost and LightGBM with seeds 1 through 5 alongside the original seed 42. We chose these
two models after seeing the original closed-set results. Each led on one dataset, so treat this comparison
as exploratory. The original 15-model tables and demo still use seed 42. Each pair below shares a test split.
The sample standard deviation and t-interval describe variation over seeds. Test rows can overlap across seeds.

<!-- results:repeats -->
| Dataset | Model | Paired seeds | Mean F1 | F1 SD | 95% t-interval | Mean FPR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| UNSW-NB15 training set | XGBoost | 6 | 0.93864 | 0.00244 | 0.93609 to 0.94121 | 7.9126% |
| UNSW-NB15 training set | LightGBM | 6 | 0.93833 | 0.00231 | 0.93590 to 0.94076 | 7.9190% |
| CIC-IDS2017 (all days) | XGBoost | 6 | 0.99642 | 0.00036 | 0.99604 to 0.99680 | 0.1057% |
| CIC-IDS2017 (all days) | LightGBM | 6 | 0.99645 | 0.00020 | 0.99625 to 0.99666 | 0.1005% |
<!-- /results:repeats -->

*Benchmarking* includes the individual runs, paired Wilcoxon signed-rank tests and exact McNemar tests.
Holm adjustment is applied separately to the metric comparisons and to the row-level tests.
*Explainability* shows native TreeSHAP contributions to raw scores for the two baseline trees, globally,
by true category and for one example per category. The saved test sample caps rows per category.
Feature attribution describes model behaviour and cannot establish cause.

### Feature selection and calibration (Phase 7)

**What changes when we reduce the inputs?** Each comparison uses the same two trees, datasets and six
seeds as the repeat study. Each feature method reuses the corresponding full-feature model's tuned
hyperparameters, class weights and exact split. This isolates the effect of changing the inputs. A new
search for every method could produce different results.

The training partition alone determines the selected inputs. Variance ranking, mutual information and
random-forest recursive elimination keep half the encoded columns, rounded down. PCA projects onto the
same number of components. Correlation filtering drops a column when its absolute correlation with a
retained column exceeds 0.95. Its output count can vary by seed.

<!-- results:feature_ablation -->
| Dataset | Model | Method | Mean inputs | Default F1 | F1 SD | Default FPR | Recall at 1% budget | Test FPR at 1% budget |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| UNSW-NB15 | LightGBM | All features | 60.0 | 0.93833 | 0.00231 | 7.919% | 78.206% | 1.044% |
| UNSW-NB15 | LightGBM | Variance | 30.0 | 0.93526 | 0.00133 | 8.249% | 77.003% | 1.065% |
| UNSW-NB15 | LightGBM | Correlation | 51.8 | 0.93777 | 0.00237 | 8.122% | 77.836% | 1.089% |
| UNSW-NB15 | LightGBM | Mutual information | 30.0 | 0.93757 | 0.00200 | 8.207% | 77.732% | 1.062% |
| UNSW-NB15 | LightGBM | Recursive elimination | 30.0 | 0.93798 | 0.00202 | 8.035% | 78.034% | 1.078% |
| UNSW-NB15 | LightGBM | PCA | 30.0 | 0.92431 | 0.00143 | 11.314% | 68.894% | 1.064% |
| UNSW-NB15 | XGBoost | All features | 60.0 | 0.93864 | 0.00244 | 7.913% | 78.777% | 1.044% |
| UNSW-NB15 | XGBoost | Variance | 30.0 | 0.93527 | 0.00205 | 8.247% | 77.215% | 1.035% |
| UNSW-NB15 | XGBoost | Correlation | 51.8 | 0.93764 | 0.00267 | 8.157% | 78.054% | 1.035% |
| UNSW-NB15 | XGBoost | Mutual information | 30.0 | 0.93751 | 0.00228 | 8.077% | 78.009% | 1.046% |
| UNSW-NB15 | XGBoost | Recursive elimination | 30.0 | 0.93770 | 0.00244 | 7.990% | 78.205% | 1.062% |
| UNSW-NB15 | XGBoost | PCA | 30.0 | 0.92361 | 0.00154 | 11.162% | 68.851% | 1.038% |
| CIC-IDS2017 | LightGBM | All features | 69.0 | 0.99645 | 0.00020 | 0.101% | 99.978% | 0.967% |
| CIC-IDS2017 | LightGBM | Variance | 34.0 | 0.99597 | 0.00022 | 0.120% | 99.980% | 1.000% |
| CIC-IDS2017 | LightGBM | Correlation | 44.5 | 0.99636 | 0.00020 | 0.105% | 99.981% | 0.976% |
| CIC-IDS2017 | LightGBM | Mutual information | 34.0 | 0.99475 | 0.00056 | 0.162% | 99.972% | 0.969% |
| CIC-IDS2017 | LightGBM | Recursive elimination | 34.0 | 0.99601 | 0.00069 | 0.115% | 99.974% | 0.982% |
| CIC-IDS2017 | LightGBM | PCA | 34.0 | 0.98964 | 0.00081 | 0.278% | 99.820% | 0.977% |
| CIC-IDS2017 | XGBoost | All features | 69.0 | 0.99642 | 0.00036 | 0.106% | 99.978% | 1.005% |
| CIC-IDS2017 | XGBoost | Variance | 34.0 | 0.99585 | 0.00034 | 0.127% | 99.982% | 0.984% |
| CIC-IDS2017 | XGBoost | Correlation | 44.5 | 0.99638 | 0.00031 | 0.108% | 99.981% | 0.990% |
| CIC-IDS2017 | XGBoost | Mutual information | 34.0 | 0.99343 | 0.00060 | 0.209% | 99.969% | 0.997% |
| CIC-IDS2017 | XGBoost | Recursive elimination | 34.0 | 0.99589 | 0.00087 | 0.123% | 99.976% | 0.978% |
| CIC-IDS2017 | XGBoost | PCA | 34.0 | 0.99039 | 0.00074 | 0.254% | 99.835% | 1.000% |
<!-- /results:feature_ablation -->

**What changes when the alarm threshold moves?** This table holds the full-feature model and scores
fixed. It compares the default threshold of 0.5 with thresholds chosen on validation to maximise recall
within each false-positive rate (FPR) budget. The observed test rate can exceed the budget. These are
decision thresholds. The study does not recalibrate the predicted probabilities.

<!-- results:threshold_ablation -->
| Dataset | Model | Rule | Validation FPR | Test FPR | Test recall | Test F1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| UNSW-NB15 | LightGBM | Default (0.5) | 7.7697% | 7.9190% | 94.885% | 0.93833 |
| UNSW-NB15 | LightGBM | 1% FPR | 0.9829% | 1.0439% | 78.206% | 0.87289 |
| UNSW-NB15 | LightGBM | 0.1% FPR | 0.0964% | 0.1285% | 55.565% | 0.70969 |
| UNSW-NB15 | XGBoost | Default (0.5) | 7.5834% | 7.9126% | 94.940% | 0.93864 |
| UNSW-NB15 | XGBoost | 1% FPR | 0.9829% | 1.0439% | 78.777% | 0.87651 |
| UNSW-NB15 | XGBoost | 0.1% FPR | 0.0964% | 0.1333% | 56.905% | 0.72288 |
| CIC-IDS2017 | LightGBM | Default (0.5) | 0.1111% | 0.1005% | 99.865% | 0.99645 |
| CIC-IDS2017 | LightGBM | 1% FPR | 0.9770% | 0.9665% | 99.978% | 0.97292 |
| CIC-IDS2017 | LightGBM | 0.1% FPR | 0.0973% | 0.0884% | 99.792% | 0.99643 |
| CIC-IDS2017 | XGBoost | Default (0.5) | 0.1243% | 0.1057% | 99.888% | 0.99642 |
| CIC-IDS2017 | XGBoost | 1% FPR | 0.9894% | 1.0049% | 99.978% | 0.97188 |
| CIC-IDS2017 | XGBoost | 0.1% FPR | 0.0968% | 0.0834% | 99.785% | 0.99654 |
<!-- /results:threshold_ablation -->

Means weight each seed equally. The paired two-sided Wilcoxon tests compare default F1 for each feature
method against all inputs, then test changes in FPR and recall for both calibration budgets against
the default on all inputs. Holm adjustment covers each family separately across both models and datasets.
With only six overlapping splits, these tests have limited power.

<!-- results:ablation_tests -->
| Holm family | Paired tests | Adjusted p < 0.05 | Smallest adjusted p |
| :--- | ---: | ---: | ---: |
| Feature selection | 20 | 0 | 0.6250 |
| Calibration | 16 | 0 | 0.5000 |
<!-- /results:ablation_tests -->

All inputs gave the highest mean default F1 in all four model and dataset comparisons. PCA had the
largest drop. On UNSW-NB15 the 1% budget reduced false alarms and recall. On CIC-IDS2017 it raised
both because the default false-alarm rate was already below 1%. No difference reached the 5% level
after Holm adjustment. These comparisons do not establish equivalence.

In **Research lab → Benchmarking → Ablations**, choose a model, threshold and feature method to inspect
the full comparison. The [individual observations](results/ablation_observations.csv) link every score
to its run and control. The [paired tests](results/ablation_tests.csv) include mean changes, intervals
and rank-biserial effects.

### Design choices

The original comparisons use the following settings.

| Choice | Why |
|:---|:---|
| Remove exact duplicates before splitting | otherwise identical rows sit in both train and test and inflate scores |
| Fit the pipeline on train only; thresholds from validation | no information from the test split reaches the model |
| Class weights, no oversampling | keeps the real class balance in validation and test |
| Fixed-FPR operating points next to the default | a single default threshold hides the false-alarm cost |
| Benign-only training for anomaly detectors | the only detectors that, in principle, need no attack examples |
| Same seed (42) and split for all detectors | differences come from the detector, not the data |

### Performance

Measured during the baseline runs on this machine:

<!-- results:hardware -->
NVIDIA GeForce RTX 4060 Laptop GPU (9 GB); 8 CPU cores (16 threads); 25.4 GB RAM; Windows-11-10.0.26300-SP0; Python 3.12.10, PyTorch 2.11.0+cu128, numpy 2.5.5, scikit-learn 1.10.0, xgboost 3.4.1, lightgbm 4.7.0.
<!-- /results:hardware -->

Training time excludes data preparation. "One flow" is the time to score a single connection; "Flows / s" is the
batch throughput on the test set.

<details>
<summary><b>UNSW-NB15: speed and size</b></summary>

<!-- results:perf_unsw -->
| Model | Device | Training rows | Training (s) | Tuning (s) | One flow (ms) | Flows / s (batch) | Size (MB) | Parameters |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | cpu | 75,418 | 1.9 | 19.4 | 10.405 | 300,144 | 15.38 | – |
| XGBoost | cpu | 75,418 | 2.1 | 21.3 | 0.328 | 827,982 | 1.60 | – |
| LightGBM | cpu | 75,418 | 1.3 | 21.8 | 0.392 | 444,959 | 0.89 | – |
| SVM (RBF) | cpu | 50,000 | 45.4 | 21.6 | 0.813 | 1,574 | 0.87 | – |
| k-NN | cpu | 75,418 | 0.1 | 14.5 | 1.166 | 2,402 | 4.67 | – |
| Decision Tree | cpu | 75,418 | 1.0 | 14.6 | 0.084 | 7,365,326 | 0.07 | – |
| Logistic Regression | cpu | 75,418 | 0.9 | 7.1 | 0.103 | 17,834,795 | 0.01 | – |
| MLP | cuda | 75,418 | 15.1 | reused¹ | 0.770 | 1,450,038 | 0.81 | 197,506 |
| 1D-CNN | cuda | 75,418 | 28.1 | reused¹ | 0.860 | 366,348 | 0.28 | 64,866 |
| LSTM | cuda | 75,418 | 12.3 | 45.1 | 0.664 | 283,686 | 0.33 | 79,170 |
| GRU | cuda | 75,418 | 11.4 | 44.5 | 0.637 | 274,360 | 0.26 | 61,506 |
| CNN-LSTM | cuda | 75,418 | 15.6 | 58.1 | 1.047 | 161,780 | 0.75 | 182,466 |
| Autoencoder | cuda | 36,323 | 11.3 | 7.3 | 1.144 | 3,407,121 | 0.08 | 14,492 |
| Isolation Forest | cpu | 36,323 | 0.4 | none | 11.328 | 95,929 | 0.51 | – |
| One-Class SVM | cpu | 20,000 | 0.4 | none | 0.177 | 58,191 | 0.03 | – |

¹ The search result of an earlier identical run was reused, so no tuning time was spent in this run.
<!-- /results:perf_unsw -->

</details>

<details>
<summary><b>CIC-IDS2017: speed and size</b></summary>

<!-- results:perf_cic -->
| Model | Device | Training rows | Training (s) | Tuning (s) | One flow (ms) | Flows / s (batch) | Size (MB) | Parameters |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | cpu | 574,840 | 39.5 | 28.5 | 10.818 | 350,943 | 6.52 | – |
| XGBoost | cpu | 574,840 | 4.5 | 31.9 | 0.269 | 3,254,481 | 0.18 | – |
| LightGBM | cpu | 574,840 | 9.4 | 31.6 | 0.414 | 398,720 | 1.42 | – |
| SVM (RBF) | cpu | 50,000 | 19.2 | 12.5 | 0.449 | 3,433 | 0.64 | – |
| k-NN | cpu | 200,000 | 0.1 | 12.2 | 5.845 | 8,239 | 20.63 | – |
| Decision Tree | cpu | 574,840 | 13.6 | 28.5 | 0.083 | 6,831,634 | 0.05 | – |
| Logistic Regression | cpu | 574,840 | 10.5 | 15.6 | 0.101 | 15,661,892 | 0.01 | – |
| MLP | cuda | 574,840 | 68.6 | 27.5 | 0.631 | 3,178,289 | 0.09 | 17,730 |
| 1D-CNN | cuda | 574,840 | 38.9 | 60.1 | 0.801 | 211,705 | 1.24 | 304,514 |
| LSTM | cuda | 574,840 | 16.8 | 56.5 | 0.619 | 202,993 | 0.33 | 79,170 |
| GRU | cuda | 574,840 | 44.8 | 55.6 | 0.693 | 378,851 | 0.09 | 18,626 |
| CNN-LSTM | cuda | 574,840 | 32.0 | 73.0 | 1.138 | 177,519 | 0.40 | 95,938 |
| Autoencoder | cuda | 489,506 | 46.1 | 18.4 | 1.004 | 2,548,905 | 0.18 | 39,397 |
| Isolation Forest | cpu | 489,506 | 0.7 | none | 12.312 | 90,412 | 0.38 | – |
| One-Class SVM | cpu | 20,000 | 0.4 | none | 0.176 | 56,749 | 0.06 | – |
<!-- /results:perf_cic -->

</details>

To look at the results, a laptop without a GPU is enough: the demo scores on the CPU. Retraining everything needs a
machine like the one above; the CIC-IDS2017 row budget of 1,000,000 was chosen to fit in its memory.

### Project structure

```text
ids-models/
├── run.bat / run.sh              one-command start (sets up backend/.venv on the first run)
├── backend/
│   ├── serve.py                  starts the server and opens the browser
│   ├── app/
│   │   ├── main.py               FastAPI app; serves the API and the built website
│   │   ├── core/store.py         file storage: one JSON file per dataset and per run
│   │   ├── data/                 ingestion, label mapping, cleaning, split, fitted pipeline
│   │   ├── models/               the 15 detectors (traditional/, deep_learning/, anomaly_detection/) and hybrid/
│   │   ├── training/             trainers, tuning, checkpoints
│   │   ├── evaluation/           metrics, fixed-FPR thresholds, unseen-attack report, statistics
│   │   ├── experiments/          baseline, leave-one-attack-out, cross-dataset and hybrid evaluation
│   │   ├── services/demo.py      live demo: loads models once, scores test rows
│   │   └── api/                  HTTP endpoints (datasets, experiments, zeroday, site)
│   ├── scripts/
│   │   ├── reproduce.py          rebuilds the datasets and queues every experiment (--seeds for repeats)
│   │   ├── run_hybrid.py         evaluates the hybrid on seed 42 splits (no retraining)
│   │   ├── run_ablations.py      fits the five feature variants for each tree control
│   │   ├── ablation_results.py   checks all thresholds and exports paired ablations
│   │   ├── paired_tests.py       verifies paired predictions and saves McNemar tests
│   │   ├── tree_explanations.py  computes TreeSHAP from the committed demo samples
│   │   └── readme_results.py     writes the result tables of this README from results/
│   └── tests/                    pytest suite
├── frontend/                     React + TypeScript site; dist/ is the committed build
├── docs/
│   ├── experiments/              the experiment batches behind every result (JSON)
│   ├── screenshots/              images used in this README
│   ├── HANDOFF.md                current status, rules and next steps: read first to continue the work
│   └── DEVLOG.md, PHASE_*.md     development log and per-phase reports
├── datasets/                     raw CSVs go in raw/ (not committed); manifest_raw.json lists their SHA-256
├── results/                      committed: run records, models, pipelines, logs, summary.csv
├── data/                         uploaded datasets (not committed)
└── cache/                        re-creatable speed-ups (not committed; safe to delete)
```

### Reproducing the results

1. Put the raw files in `datasets/raw/`. That is the UNSW-NB15
   training-set CSV, and the eight CIC-IDS2017 *MachineLearningCVE* day files in `datasets/raw/MachineLearningCVE/`.
   `datasets/manifest_raw.json` lists every file with its SHA-256.
2. Start the platform with `run.bat` or `./run.sh`.
3. In a second terminal, from the repository folder, register the datasets and queue all the experiments:

   ```bash
   backend\.venv\Scripts\python backend\scripts\reproduce.py     # Windows
   backend/.venv/bin/python backend/scripts/reproduce.py         # macOS / Linux
   ```

   The script checks that the files are byte-identical to the ones used here, and queues the five batches in
   `docs/experiments/`. Add `--only 1,3` to queue only some of them. Follow the runs in *Research lab → Training monitor*.
4. Once training finishes, stop the server. From the repository root with the backend environment activated,
   the following commands regenerate the hybrid analyses, run the extra seeds and rebuild the derived results.
   The repeat command adds new run records each time. The hybrid script replaces matching hybrid records.
   Use only trusted local model artifacts. McNemar tests require the full prepared splits.

   ```bash
   python backend/scripts/run_hybrid.py
   python backend/scripts/reproduce.py --local --only 1,2 --models xgboost,lightgbm --seeds 1,2,3,4,5
   python backend/scripts/paired_tests.py
   python backend/scripts/tree_explanations.py
   python backend/scripts/run_ablations.py
   python backend/scripts/ablation_results.py --verify
   ```
   The ablation runner uses the prepared matrices for all six seeds. It skips completed variants
   linked to the same control. The verification step replays the saved models on their original validation
   and test arrays. Use `python backend/scripts/ablation_results.py --check` to check the tables on a
   clone without training caches.
5. Regenerate the README tables from the new results.

   ```bash
   backend\.venv\Scripts\python backend\scripts\readme_results.py     # Windows
   backend/.venv/bin/python backend/scripts/readme_results.py         # macOS / Linux
   ```

Elapsed worker time includes data preparation or cache reads, fitting, tuning and scoring for the original
batches. Feature ablation times include fitting, scoring and saving the model. The two trees share
selector fitting and projection time, which is recorded separately in each run and excluded here.

<!-- results:runtimes -->
| Experiment | Trained on | Runs | Recorded compute time (min) |
| :--- | :--- | ---: | ---: |
| Closed set including repeats | CIC-IDS2017 (all days) | 25 | 25.5 |
| Closed set including repeats | UNSW-NB15 training set | 25 | 13.8 |
| Leave-one-attack-out | CIC-IDS2017 (all days) | 56 | 19.2 |
| Leave-one-attack-out | UNSW-NB15 training set | 72 | 5.7 |
| Cross-dataset | CIC-IDS2017 (all days) | 8 | 1.5 |
| Cross-dataset | UNSW-NB15 training set | 8 | 0.9 |
| Feature ablation fits | CIC-IDS2017 (all days) | 60 | 6.2 |
| Feature ablation fits | UNSW-NB15 training set | 60 | 1.5 |
<!-- /results:runtimes -->

Runs are deterministic for a given seed on the same hardware and library versions. Every record stores its full
configuration, and *Reproduce* in the Research lab re-runs it.

### API and configuration

The full interactive API reference is at **http://127.0.0.1:8000/docs** while the platform runs. The main endpoints:

| Endpoint | What it does |
|:---|:---|
| `POST /api/datasets` | upload a CSV (profiled and validated) |
| `POST /api/experiments` | queue baseline runs: dataset, models, preprocessing, tuning |
| `POST /api/zeroday/loaco` | queue leave-one-attack-out runs (models × hidden attack types) |
| `POST /api/zeroday/cross` | queue cross-dataset runs (both directions) |
| `GET /api/experiments/{id}` | one run: status, configuration and all metrics |
| `GET /api/site/results` | the summary behind the website's charts |
| `POST /api/site/demo` | score one test row with every baseline model |

Settings are environment variables:

| Variable | Default | Meaning |
|:---|:---|:---|
| `IDS_DATA_DIR` | the repository folder | where `data/`, `results/` and `cache/` live |
| `IDS_PORT` | `8000` | port used by `run.bat` / `run.sh` |
| `IDS_MAX_UPLOAD_MB` | `4096` | largest accepted upload |
| `IDS_N_JOBS` | `-1` (all cores) | CPU threads per model |
| `IDS_MAX_WORKERS` | `1` | experiments run at the same time |
| `IDS_READ_ONLY` | `0` | `1` = show results without ever writing (for a second viewer while training) |
| `IDS_LOG_LEVEL` | `INFO` | log detail |

**Files.**
- `results/experiments/<id>.json`: one run, with its configuration, status, metrics, timing and hardware.
- `results/summary.csv`: one row per completed run.
- `results/models/` and `results/pipelines/`: the trained models (joblib, or PyTorch for deep models) and the fitted
  preprocessing they need.
- `results/demo/`: a small sample of test rows, so the demo works without `cache/`.

### Tests

```bash
cd backend
.venv\Scripts\python -m pytest -q        # Windows
.venv/bin/python -m pytest -q            # macOS / Linux
```

The backend tests use synthetic data and isolated result folders. They cover
- ingestion and validation;
- label mapping;
- leakage-safe preprocessing, including that hidden attack rows never reach training;
- every detector's training, saving and exact reproduction;
- fixed-FPR thresholds;
- resumable deep training;
- the file store;
- the HTTP API;
- the website backend: the demo against stored records, edge cases, the read-only mode, and a fresh clone without `cache/`;
- hybrid decision states, source-only calibration, transfer caches, batch timing and CSV updates.
- paired statistics, attribution record IDs and PDF and CSV results exports.
- train-only feature selection, matched controls and threshold comparisons.

### Tech stack

- **Backend:** Python 3, FastAPI, scikit-learn, XGBoost, LightGBM, PyTorch, pandas, NumPy, PyArrow, SciPy, ReportLab.
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts; IBM Plex fonts, bundled so the site works offline.
- **Storage:** plain JSON, CSV and model files; no database.

### Limitations and future work

- **CIC-IDS2017 is a sample.** It is used through a 1,000,000-row class-aware sample, not all 2.8 million rows. SVM and
  k-NN are trained and scored on capped subsets, because their cost grows with the data. Both are marked in the tables.
- **Leave-one-attack-out is untuned.** The runs use default settings, and one attack type is hidden at a time.
  Combinations of hidden types have not been tested.
- **Few shared features across datasets.** The cross-dataset test only has 13 shared measurements, which limits every
  model; richer feature alignment is future work.
- **Repeat coverage.** Only the two closed-set boosted trees have repeat runs. LOACO, transfer and hybrid
  comparisons still use a single seed. No independent deployment dataset was collected.
- **Reports.** The Lab generates results exports. The full submission report awaits its required section list.

### References

- N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems," *Military
  Communications and Information Systems Conference (MilCIS)*, 2015. Dataset:
  https://research.unsw.edu.au/projects/unsw-nb15-dataset
- I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward generating a new intrusion detection dataset and intrusion
  traffic characterization," *ICISSP*, 2018. Dataset: https://www.unb.ca/cic/datasets/ids-2017.html
- F. T. Liu, K. M. Ting and Z.-H. Zhou, "Isolation forest," *IEEE ICDM*, 2008.
- B. Schölkopf et al., "Estimating the support of a high-dimensional distribution," *Neural Computation*, 2001.
- T. Chen and C. Guestrin, "XGBoost: a scalable tree boosting system," *KDD*, 2016.
- G. Ke et al., "LightGBM: a highly efficient gradient boosting decision tree," *NeurIPS*, 2017.

### License and acknowledgements

No license has been chosen yet; until one is added, all rights are reserved by the authors.

Built as the M.Tech minor project (MCN433P) at RV College of Engineering. Thanks to UNSW Canberra and the Canadian
Institute for Cybersecurity (University of New Brunswick) for publishing the datasets.

</details>
