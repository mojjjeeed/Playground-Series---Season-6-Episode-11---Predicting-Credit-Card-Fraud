# Playground Series S6E11: Predicting Credit Card Fraud

Code, notebooks and submission files for Kaggle's [Playground Series, Season 6, Episode 11](https://www.kaggle.com/competitions/playground-series-s6e11) (November 2026).

**Final result: #171 of 3,769 teams, private ROC AUC 0.94947.**
The best private score among all 37 of my submissions was 0.94950 (`own_stack_v3`, built only from my own models). The winner scored 0.95019.

| | Value |
|---|---|
| Task | Binary classification, `is_fraud` |
| Metric | ROC AUC |
| Train / test rows | 699,960 / 299,984 (synthetic, generated from an original dataset) |
| Original dataset | 20,000 rows (`original_data/gh_dataset.csv`) |
| Fraud rate | 1.67% |
| Features | 24: 13 numeric (amount, velocity, distances, ages, risk scores, ...), 5 categorical (merchant category, card type, auth method, channel, device), 6 boolean flags |
| Public / private split | 20% / 80% of test |
| CV | Same 5 stratified folds for every model (`src/common.py`), so all out-of-fold (OOF) predictions can be stacked |

---

## Progress at a glance

| Date (2026) | Milestone | CV AUC | Public | Private |
|---|---|---|---|---|
| Nov 1 | First LightGBM, depth 3, raw features | 0.94763 | 0.94814 | 0.94462 |
| Nov 2 | 9-member stack of GBDT seeds, linear model, RealMLP | 0.94784 | 0.94825 | 0.94514 |
| Nov 2 | **Digit keys + per-value target encoding** (4-leaf LightGBM) | 0.95028 | 0.95083 | 0.94770 |
| Nov 2 | Hill climb over digit-feature LGBM / XGB / CatBoost | 0.95050 | 0.95112 | 0.94806 |
| Nov 4 | Mega-stack: public OOF bank + GPT-2 + 22 own models | 0.95212 | 0.95204 | 0.94932 |
| Nov 5 | K8 two-stack, 103 members (with and without GPT-2) | 0.95227 | 0.95257 | 0.94916 |
| Nov 11 | **Own models only v1** (own GPT-2 trained on TPU) | 0.95139 | 0.95172 | 0.94902 |
| Nov 11 | Pooled: public wide LM stack + 0.05 × own GPT-2 | 0.95256 | 0.95291 | 0.94837 |
| Nov 24 | Own v2: 90 members, K11 model zoo + GLM-boost | 0.95181 | 0.95226 | 0.94934 |
| Nov 25 | **Own v3: + label-anywhere GPT-2 (20 epochs, TPU)** | 0.95196 | 0.95250 | **0.94950** |
| Nov 28 | Own v4: v3 + zero-fraud zone floor | 0.95201 | 0.95253 | 0.94948 |
| Nov 29 | **Mega v1: 370 same-fold members (public + own) + zone floor** | 0.95272 | **0.95312** | 0.94947 |

The public board ranked the pooled and mega stacks first. The private board ranked my own-models-only stacks first. More on that under [Lessons](#lessons).

![Public, private and CV score of every submission, in order](figures/progress.png)

---

## How the work went

### Phase 1: EDA and baselines (Nov 1)

`notebooks/01_EDA_Credit_Card_Fraud.ipynb`, `src/01_*` to `src/05_*`

- EDA: fraud rate by category and channel/auth method, numeric distributions, correlations, a rolling fraud rate by row id (flat, no leak), and LightGBM importances. Plots are in `figures/`.

<p>
<img src="figures/eda_categorical_rates.png" width="62%" alt="Fraud rate by category">
<img src="figures/eda_lgbm_importance.png" width="34%" alt="LightGBM gain importance">
</p>

<details>
<summary>More EDA plots</summary>

![Numeric distributions](figures/eda_numeric_dists.png)
![Fraud rate by numeric bins](figures/eda_numeric_rate_bins.png)
![Channel x auth method](figures/eda_channel_auth.png)
![Correlations](figures/eda_corr.png)
![Fraud rate by row id](figures/eda_id_rolling.png)

</details>

- Baselines on the fixed 5 folds:

| Model | CV AUC |
|---|---|
| LightGBM depth 3 | 0.94763 |
| XGBoost depth 3 | 0.94749 |
| LightGBM + 32 GPT-2 embedding PCA components | 0.94682 |
| CatBoost depth 4 | 0.94677 |
| Spline logistic regression | 0.94391 |
| RealMLP (TD, 24 epochs) | 0.94296 |

- GPT-2 row embeddings and row-wise "fraud explanations" were generated (`src/05_*`). Embeddings as features did not beat the plain GBDT.
- TabPFN and TabICL tabular foundation models were tried on a Kaggle GPU (`src/04_*`, `src/K1_*`). They added about zero to the stack.

### Phase 2: Ensembling with honest CV (Nov 1–2)

`src/06_Ensemble_HillClimb_and_Stacking.py`, `src/08_GBDT_Seeds_and_Variants.py`

- Hill climbing and an L2 logistic-regression stack, both scored with **nested CV** so the weights never see the fold they are scored on.
- Seed averaging (LightGBM 5 seeds, XGBoost 3 seeds) gave CV 0.94786. That was the ceiling for raw-feature models.

### Phase 3: Digit features (Nov 2)

`src/09_Digit_Value_TE_Features_LGBM.py`, `src/10_*`, `src/digit_features.py`

- The synthetic generator writes numbers digit by digit, so individual digits and exact values carry signal. Following G. Mamarin's public notebook (LB 0.95095), I built **digit keys + per-value target encodings** inside each fold and fed them to a 4-leaf LightGBM. That single change moved CV from 0.9477 to **0.9503**.
- LightGBM / XGBoost / CatBoost on these features, hill-climbed: nested CV 0.95050, public 0.95112.
- Probes that didn't help: extra key groups (`src/fe_probe.py`), kNN "recitation" similarity to the original rows (`src/orig_knn_probe.py`, `src/orig_recitation_probe.py`).

### Phase 4: Mega-stacks with public OOF banks (Nov 4–5)

`src/11_*`, `src/K2_*`, `src/K3_*`, `src/K5_*`, `src/K6_*`, `src/K7_*`, `src/K8_*`

- Many public notebooks published OOF/test pairs on the same 5-fold split, so they could be stacked with mine. I built L2-LR stacks over 58 to 112 members (public OOF bank, a public GPT-2 target-first classifier, TabPFN-3.5 pairs, 22 of my own models). Best nested CV: 0.95212.
- Published a public-members-only write-up notebook (90 members, CV 0.95210, LB 0.95210).
- **K8 two-stack:** the rank mean of a 103-member stack with GPT-2 and one without. Public 0.95257, nested CV 0.95227.
- Finding: the public board preferred less GPT-2 weight than CV did. All the public gains here were inside ±0.0003 public noise.

### Phase 5: Own models only (Nov 7 onward)

From Nov 7 the rule was to **stack only my own models**. Re-implementing public ideas was fine; using other people's OOF files was not. The goal was a result built from my own work, not a re-blend of shared files.

**K9: GPT-2 "Storyteller" on a TPU** (`src/K9_GPT2_Storyteller_TPU.py`, `tools/make_k9_variant.py`, `tools/k9_chain.sh`)

- Re-implemented Chris Deotte's S6E10 recipe in pure JAX:
  1. fine-tune GPT-2 on the original data (a GReaT-style replica of the generator);
  2. train label-first classifiers per fold;
  3. score each row with a Bayes log-likelihood ratio over random field orders.
- Compact ~1,466-token vocabulary, fp32 residual stream with bf16 matmuls. Outputs were checked against Hugging Face's PyTorch GPT-2 and GPT-Neo-125M.
- Ran on Kaggle's free **TPU v5e-8**: replica 60 epochs in 9 min, about 3 min per fold epoch. GPU cost had made this impractical before.
- The fold-0 probe peaked at epoch 5–6, so target-first runs used 5 epochs. GPT-2 target-first scored 0.9500 OOF; GPT-Neo-125M was weaker at 0.9478.

**K11: feature lab and model zoo** (`src/K11_Feature_Lab_Model_Zoo.py`, `src/zoo_lib.py`, `tools/make_k11.py`)

- Cross-fitted target encodings, GPT-2 BPE token-pooled rates, an additive GLM, and **GLM-boost** (shallow trees boosted from the GLM logit, after megayak's public recipe). My GLM-boost matched the public number: 0.95138 from a single seed.
- Value of each family, measured by dropping it from the 29-member K11 stack (nested CV 0.95186): language model +3.5e-4, GLM-boost trees +1.7e-4, GLM +0.7e-4. Foundation models, plain trees and neural nets added nothing. A second independent LM run added about +0.8e-4 more.

![What each model family added to the own-models stack](figures/family_value.png)

- Failed: feeding the LM's per-field log-likelihood ratios into the GLM or booster (0.95141, worse than stacking the two). The joint sparse token-trie GLM overfit (0.9473).

**K10: own stack** (`src/K10_Own_Stack.py`)

- One L2 logistic regression on the logits of every own member, on the same 5 folds.
- v1 (32 members): CV 0.95139, public 0.95172.
- v2 (90 members): CV 0.95181, public 0.95226.

**K13: compact-format LM, label-anywhere** (`src/K13_Compact_LM_TPU.py`, `tools/make_k13_variant.py`)

- Compact row format of about 66 tokens per row instead of 224. Readouts: target-first, label-anywhere, and a "Detective" (label-last) readout.
- Deotte's S6E10 notes showed label-anywhere needs about 20+ epochs, so it was trained for 20. The result was my **best language model at 0.9510 OOF**, just behind GLM-boost (0.9515), the best single model overall.
- **Own v3** (95 members): CV 0.95196, with 4 of 5 folds improved. Public 0.95250, **private 0.94950, my best**.
- A second seed (`k13-any-s2`) added nothing (CV 0.951969 vs 0.951960, fold 0 worse), so `own_stack_v5` was never submitted.

![Best single models by out-of-fold AUC](figures/single_models.png)

### Phase 6: Last-week checks and the mega stack (Nov 24–29)

`src/13_*`, `src/14_*`, `src/K14_*` to `src/K28_*`

- **Noise analysis** (`src/14_*`): one 60k-row public score has sd ≈ 0.003, and about 300 teams sat within ±3e-4 AUC. Public scores of 0.96–0.99 can be reached by fitting a few dozen public labels through score feedback. Knowing the labels of the ~20 worst-ranked public frauds alone moves AUC from 0.959 to 0.968 in simulation. I decided not to probe public labels: it doesn't transfer to the 80% private board.
- **Zero-fraud zone floor** (`src/K15_Zone_Floor.py`): test rows in feature regions with no training frauds (thresholds with a 10% margin) are moved below all other rows. It gained +4.8e-5 CV on 5/5 folds, but lost 2e-5 on private.
- **Mega stack** (`src/K16_load_banks.py` → `src/K17_Mega_Stack.py` → `src/K18_Blend_Stacks.py` → `src/K19_Write_Final.py` → `K15`): 454 same-fold pairs (388 public from 20 banks + 68 own), cut to 370 after an AUC ≥ 0.945 filter and de-duplication. L2 LR stacks on rank-logit and probit inputs, plus random-subspace bagging and the zone floor. CV 0.95272, **public 0.95312** (best public).
- Checks that found nothing:

| Check | Script | Result |
|---|---|---|
| Neural level-2 stacker | `K20_NN_Stacker.py` | −2e-5 to 0 |
| Banks published on Nov 29 | `K21`–`K23` | −1.6e-5 |
| Test-file alignment of all 370 members | `K24_Test_Side_Audit.py` | no misaligned member |
| Duplicate rows (train/test/across) | `K25_Zones_And_Dups.py` | none |
| Wider "staircase" fraud-free zones | `K25_Zones_And_Dups.py` | −4e-5 to −44e-5 |
| Per-fold ranks, fraud rows weighted 4× | `K26_Stacker_Variants.py` | −1.3e-5, −3.0e-5 |
| Row-id signal, raw-text float formatting | `K27_Id_And_Text_Checks.py` | none (id AUC 0.4986) |
| Second GPT-2 seed on the mega stack | `K28_Add_Seed2_GPT.py` | ±0 |

---

## Final standing

- **#171 of 3,769, private 0.94947** (`mega_v1_zones`). Winner 0.95019, #2 0.95006.
- `own_stack_v3` would have scored 0.94950 on private, about 35 places higher (#132–138).
- The public board was a poor guide. The winner was #848 on public (0.95306, below my 0.95312). Most of the private top 15 came from public ranks 570–980, and the public #1 (0.98888) was not in the private top 49.

![Public vs private score for submissions from Nov 4 on](figures/public_vs_private.png)

### Public minus private, by file type

| File type | Public − private |
|---|---|
| Own-models-only stacks | 0.0027 – 0.0035 |
| Mega stack (public + own) | 0.0036 |
| Pooled (public wide LM stack test file) | 0.0045 |

Late-competition public banks were inflated on the public 20%, and that inflation didn't carry to private.

## Lessons

1. **Stack your own models.** Public OOF banks raised CV and public scores but not private. Late banks often carry test predictions that have been tuned to the public board.
2. **CV over the public board.** The 700k-row CV was a better predictor than 60k public rows (sd 0.003).
3. **The language model added the most to the stack.** GLM-boost was the best single model, but GPT-2 (label-anywhere at 20 epochs, trained cheaply on a free TPU) brought the most new signal.
4. **Skip tiny label-derived rules** like the zone floor. A +5e-5 CV gain from a few dozen rows didn't survive private.
5. **Hedge the two final picks** with different kinds of files (best own-only + best other), not two near-duplicates.

---

## Repository layout

```
src/            all code, as "# %%" percent-format .py scripts (source of truth)
  common.py         data loading, fixed 5 folds, OOF bookkeeping
  digit_features.py digit keys + per-value target encodings
  zoo_lib.py        target encodings, token-pooled rates, additive GLM, GLM-boost
  01_ … 15_         local notebooks: EDA, baselines, ensembling, digit features, GLM-boost
  K1 … K28          Kaggle kernels (GPU/TPU) and final stacking/checks
notebooks/      executed local notebooks (01–11)
kaggle/         Kaggle kernel push folders (kernel-metadata.json + notebook)
tools/          helpers: submit.py, kaggle_read.py, kaggle_push.py, py2nb.py,
                make_k9/k11/k13 builders, k9_chain.sh, readme_charts.py
submissions/    every submission CSV (see table below)
figures/        EDA plots and README charts (tools/readme_charts.py)
artifacts/      small JSON summaries (CV leaderboard, ensemble/mega summaries)
```

Large files are **not** in the repo: competition data (`train.csv`, `test.csv`, original data), OOF arrays (`oof/`, `*.npy`), GPT-2 embeddings, the mega pool (`artifacts/*.npz`), and public notebook outputs (`external/`, 5.7 GB). Competition data is under Kaggle's rules, so download it from the competition page.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scikit-learn lightgbm xgboost catboost torch jax kaggle
echo "kaggle_api_key=<your key>" > .env
kaggle competitions download -c playground-series-s6e11 && unzip playground-series-s6e11.zip

python src/02_GBDT_Baselines_LGBM_XGB_CatBoost.py       # baselines -> oof/
python src/09_Digit_Value_TE_Features_LGBM.py           # digit features
python tools/make_k11.py                                # build the K11 Kaggle notebook
python tools/kaggle_push.py push kaggle/push_k11_zoo    # run it on Kaggle
python tools/kaggle_read.py output <owner>/<kernel>     # fetch its OOF/test outputs
python src/K10_Own_Stack.py --C 0.1 --out submissions/own_stack_v3.csv
python src/K15_Zone_Floor.py own_stack_v3 own_stack_v4  # optional zone floor
```

GPT-2 runs (K9, K13) need a Kaggle TPU v5e-8. `K10_Own_Stack.py` also takes `--exclude <regex>` to drop members. Any `# %%` script converts to a notebook with `python tools/py2nb.py src/X.py X.ipynb`.

---

## All submissions

Scores as reported by Kaggle after the competition closed. CV is nested 5-fold AUC where available. Some filenames were submitted more than once, and the CSV in `submissions/` is the latest version of that file.

| Date | File | Description | CV | Public | Private |
|---|---|---|---|---|---|
| 11-01 | `lgbm_d3.csv` | LightGBM depth 3, raw features | 0.94763 | 0.94814 | 0.94462 |
| 11-01 | `ens_hillclimb.csv` | Hill climb LGBM + XGB + Cat | 0.94777 | 0.94817 | 0.94473 |
| 11-01 | `ens_hillclimb.csv` | Hill climb v2 + LGBM-GPT-2 | 0.94780 | 0.94813 | 0.94466 |
| 11-01 | `ens_lr_stack.csv` | LR stack, 9 members | 0.94768 | 0.94811 | 0.94470 |
| 11-01 | `ens_hc_plus_stack.csv` | Rank avg of hill climb + LR stack | 0.94776 | 0.94812 | 0.94468 |
| 11-01 | `xgb_d3.csv` | XGBoost depth 3 | 0.94749 | 0.94804 | 0.94467 |
| 11-01 | `cat_d4.csv` | CatBoost depth 4 | 0.94677 | 0.94731 | 0.94412 |
| 11-01 | `lgbm_raw_gpt2pca.csv` | LGBM raw + 32 GPT-2 PCA comps | 0.94682 | 0.94699 | 0.94331 |
| 11-01 | `lr_spline.csv` | Spline logistic regression | 0.94391 | 0.94386 | 0.94039 |
| 11-01 | `realmlp_td.csv` | RealMLP TD, 24 epochs | 0.94296 | 0.94466 | 0.93959 |
| 11-02 | `queue_0530/1_ens_hc_plus_stack_cv94786.csv` | HC + LR stack, 9 members incl. seeds | 0.94786 | 0.94823 | 0.94501 |
| 11-02 | `queue_0530/2_ens_lr_stack_cv94784.csv` | LR stack, 9 members | 0.94784 | 0.94825 | 0.94514 |
| 11-02 | `queue_0530/3_lgbm_d3_5seed_cv94774.csv` | LGBM depth 3, 5 seeds | 0.94774 | 0.94809 | 0.94477 |
| 11-02 | `lgbm_digits_h10.csv` | Digit keys + per-value TE, 4-leaf LGBM | 0.95028 | 0.95083 | 0.94770 |
| 11-02 | `ens_hc_plus_stack.csv` | Digit LGBM + 9 raw-feature models | 0.95036 | 0.95091 | 0.94775 |
| 11-02 | `ens_hillclimb.csv` | Digit LGBM 5 seeds + XGB d2 + Cat d4 | 0.95050 | 0.95112 | 0.94806 |
| 11-02 | `submission_hillclimb.csv` | Hill climb (variant) | – | 0.95086 | 0.94797 |
| 11-04 | `mega_all.csv` | Public OOF bank (20) + GPT-2 + 22 own | 0.95199 | 0.95194 | 0.94925 |
| 11-04 | `mega_all.csv` | 58 members, no selection | 0.95204 | 0.95200 | 0.94930 |
| 11-04 | `mega_public_ourhelpful.csv` | 36 public + 3 own (selection-biased CV) | 0.95206 | 0.95202 | 0.94931 |
| 11-04 | `mega_all.csv` | 112 members, no selection | 0.95212 | 0.95204 | 0.94932 |
| 11-04 | `public_only_stack_90.csv` | Public members only, 90 | 0.95210 | 0.95210 | 0.94936 |
| 11-05 | `k8_twostack_w05.csv` | Two-stack, 99 members ± GPT-2 | 0.95204 | 0.95223 | 0.94922 |
| 11-05 | `k8_fusion_third_two_sov_p8.csv` | ⅓ two-stack + ⅓ Sovereign + ⅓ Part 8 | – | 0.95235 | 0.94918 |
| 11-05 | `k8_fusion_third_sov_p8_stackB.csv` | ⅓ Sovereign + ⅓ Part 8 + ⅓ own stack B | – | 0.95236 | 0.94909 |
| 11-05 | `k8_fusion_third_sov_p8_core2.csv` | ⅓ Sovereign + ⅓ Part 8 + ⅓ core two-stack | – | 0.95233 | 0.94916 |
| 11-05 | `k8_target_degpt2_0116.csv` | Sovereign + Part 8, GPT-2 share 0.151 → 0.116 | – | 0.95240 | 0.94903 |
| 11-05 | `k8_twostack_103.csv` | Two-stack, 103 members | 0.95227 | 0.95257 | 0.94916 |
| 11-05 | `submission.csv` (K8 notebook) | Same as above, from the Kaggle notebook | 0.95227 | 0.95257 | 0.94916 |
| 11-11 | `own_stack_v1.csv` | **Own only**, 32 members incl. own GPT-2 | 0.95139 | 0.95172 | 0.94902 |
| 11-11 | `pooled_v1_wide_plus_owngpt2.csv` | Public wide LM stack + 0.05 × own GPT-2 | 0.95256 | 0.95291 | 0.94837 |
| 11-24 | `own_stack_v2.csv` | **Own only**, 90 members | 0.95181 | 0.95226 | 0.94934 |
| 11-25 | `own_stack_v3.csv` | **Own only**, 95 members + K13 GPT-2 | 0.95196 | 0.95250 | **0.94950** |
| 11-28 | `own_stack_v4.csv` | **Own only**, v3 + zone floor | 0.95201 | 0.95253 | 0.94948 |
| 11-28 | `pooled_v2_zones.csv` | Pooled v1 + zone floor | 0.95261 | 0.95294 | 0.94835 |
| 11-29 | `mega_v1_zones.csv` | 370 members (public + own) + zone floor | 0.95272 | **0.95312** | 0.94947 |
| 11-29 | `mega_cln_zones.csv` | Mega without distilled/pseudo/10-fold members | 0.95267 | 0.95305 | 0.94945 |

Not submitted: `own_stack_v0.csv`, `own_stack_v5.csv` (seed-2 GPT-2, no CV gain), `k8_core_twostack.csv`, `k8_stackB.csv`, `mega_bank_gpt2*.csv`, `mega_cln.csv`, `mega_v1.csv`, `mega_v4_best.csv`, `mega_public_only.csv`, `xgb_d3_3seed.csv`. (`lgbm_d3_5seed.csv` went in as its `queue_0530/` copy.)

## Credits

Public work that ideas or members came from:

- Chris Deotte: the GPT-2 "storyteller" recipe and the stacking recipe from S6E10.
- G. Mamarin: digit keys and per-value TE.
- megayak: GLM-boost and the compact LM row format.
- goodpjw2008: OOF bank and the wide LM stack.
- sadamtorres: TabPFN/GBDT OOF pairs.
- masayakawamata: GPT-2 target-first classifier.

Thanks also to the many other Kagglers who shared same-split OOFs during the competition.
