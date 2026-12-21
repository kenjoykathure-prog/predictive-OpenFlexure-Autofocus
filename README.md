# Predictive Autofocus for the OpenFlexure Microscope Using Random Forest and Support Vector Regression

## Overview

This repository supports a study on machine learning-based predictive autofocus for the OpenFlexure Microscope (OFM). Random Forest (RF) and Support Vector Regression (SVR) models estimate the axial movement required to bring a specimen into focus using the relative sharpness of two brightfield microscopy images. Image sharpness is quantified using the Variance of Laplacian (VoL).

The approach uses a small set of numerical features rather than a deep neural network or additional optical hardware. Its performance is evaluated against a custom VoL-based autofocus search (Custom AF) and the autofocus routine provided by the OpenFlexure server (Inbuilt AF).

## Dataset and experimental design

| Dataset characteristic | Description |
| --- | --- |
| Training specimens | Five Giemsa-stained thin blood-smear slides |
| Independent fields of view | 39 |
| Through-focus Z-stacks | 40 |
| Images per stack | 85 |
| Total images | 3,400 |
| Training image pairs | 6,640 |
| Training objective | 100× oil immersion, NA 1.25 |
| Z-stack interval | 50 motor steps |
| Z-stack range | −3,000 to +1,200 motor steps relative to focus |
| Primary image-pair offset | 100 motor steps, in both directions |

The training reference focus is the median of the refined peak positions of six focus measures: VoL, Brenner gradient, Tenengrad, normalised variance, Vollath F4 and high-frequency spectral energy. The target variable (`target_step`) represents the signed movement from the primary image position to the reference focal plane, in motor steps.

## Model inputs

Each image pair consists of a primary image and a secondary image acquired at a known axial offset. Let `v1` and `v2` denote their grayscale VoL values, and `s` denote the direction of the secondary image relative to the primary image (`+1` above; `−1` below). The feature order used by the trained models is:

| Feature | Definition |
| --- | --- |
| `variance_ratio` | `v2 / (v1 + eps)` |
| `log_variance_ratio` | `ln((v2 + eps) / (v1 + eps))` |
| `dVariance_norm` | `(v2 - v1) / (v2 + v1 + eps)` |
| `toward_focus` | `s * dVariance_norm` |
| `direction` | `s` |
| `is_improving` | `1` if `v2 > v1`; otherwise `0` |

Here, `eps = 1e-12` prevents numerical division by zero. No absolute stage position is used as a predictive feature. A positive model output denotes an upward movement and a negative output denotes a downward movement.

## Model development and validation

The study evaluates RF and SVR using three partitioning strategies:

1. Random 80/20 image-pair split.
2. Leave-one-field-of-view-out validation (39 independent FOVs).
3. Leave-one-slide-out validation (five slides).

Grouped validation is used to assess generalisation beyond the individual fields and slides represented in training. Feature ablation and exploratory-offset sensitivity analyses are also included in the study. Independent evaluation requires preprocessing and hyperparameter selection to be confined to the appropriate training folds.

### Prediction performance

Results reported in the revised manuscript are shown below. MAE is expressed in motor steps.

| Validation strategy | RF MAE | RF R² | SVR MAE | SVR R² |
| --- | ---: | ---: | ---: | ---: |
| Random 80/20 split | 320 | 0.830 | 307 | 0.829 |
| Leave-one-FOV-out | 325 | 0.825 | 308 | 0.831 |
| Leave-one-slide-out | 334 | 0.817 | 315 | 0.829 |

The reported held-out-slide direction accuracy is 96.5–96.8%. These values should be checked against the final fold-local validation scripts before release (see Reproducibility status below).

The manuscript reports 95% confidence intervals from a field-of-view cluster bootstrap with 2,000 resamples (seed 42).

### Final model configuration

The supplied final-fitting notebook records these selected hyperparameters:

| Model | Configuration |
| --- | --- |
| Random Forest | `n_estimators=400`, `max_depth=12`, `min_samples_leaf=10`, `max_features=0.5`, `random_state=42` |
| SVR | RBF kernel, `C=100`, `epsilon=0.05`, `gamma=1`; standardised target via `TransformedTargetRegressor` |

The complete configurations and feature order are exported to `features_final.json`.

## Live autofocus evaluation

The four autofocus methods were compared across 355 runs on specimens excluded from model development:

- An independent Giemsa-stained thin blood smear (100× oil, NA 1.25).
- An unstained thin blood smear (100× oil, NA 1.25).
- A gastric cancer tissue section (40× dry, NA 0.65).

The nominal initial defocus distances were 500, 1,000 and 1,500 motor steps. Performance was assessed using final image sharpness, residual focus error, repeatability, autofocus time, image and stage-movement counts, and host-computer resource utilisation. To reduce dependence on the predictive models' input focus measure, the live evaluation reference excludes VoL and uses the remaining five focus measures, with drift accounted for in the reference procedure.

RF, SVR and Custom AF were executed on a laptop communicating with the Raspberry Pi-based OFM; Inbuilt AF was executed by the OpenFlexure server on the Raspberry Pi. The laptop CPU and Python memory measurements therefore do not establish on-device Raspberry Pi performance.

## Repository organisation

The following is the intended release structure. Directory names may be adapted to match the files actually deposited in this repository.

```text
.
├── README.md
├── data/                     # De-identified image data, feature tables and metadata
├── preprocessing/            # Focus-reference calculation and feature extraction
├── notebooks/                # Model development and analysis notebooks
├── final_models/             # Trained models, scalers and feature configuration
├── autofocus/                # RF, SVR and comparison autofocus implementations
├── results/                  # Validation predictions, live-test logs and statistics
├── figures/                  # Publication figures and plotting code
├── supplementary/            # Additional analyses and supporting documentation
└── requirements.txt          # Exact software dependencies for release
```

The supplied `SVR_RF_Model Training_Code.ipynb` contains the final model-fitting routines and predictive autofocus code. The training cell expects one `S1_ml_dataset.csv` through `S5_ml_dataset.csv` file per slide, with slide and feature identifiers. Its local data paths must be adapted to the repository layout.

### Trained model artifacts

The final fitting routine generates the following files in `final_models/`:

- `rf_autofocus_final.pkl` — Random Forest regressor.
- `scaler_rf_final.pkl` — RF input scaler.
- `svr_autofocus_final.pkl` — SVR with standardised target transformation.
- `scaler_svr_final.pkl` — SVR input scaler.
- `features_final.json` — ordered feature names, target units, offset, software version and selected hyperparameters.

Load model files only from trusted sources and retain the model and its corresponding feature configuration and scaler together.

## Software requirements

The supplied notebook records Python **3.11.7** and scikit-learn **1.6.1**. Its remaining Python dependencies include NumPy, pandas, joblib, OpenCV, Pillow, psutil, Jupyter and the OpenFlexure microscope client for live testing. Exact dependency versions, OpenFlexure server/client versions, Raspberry Pi model and operating-system version should be recorded in the final release's environment documentation. The RF training seed is 42.

## Reproducing the study

1. Obtain the de-identified dataset and its slide/FOV metadata.
2. Recreate the six input features and signed reference-focus targets using the documented preprocessing procedure.
3. Run the independent validation analyses using the supplied group identifiers, fitting preprocessing only within training folds and selecting hyperparameters without held-out evaluation data.
4. Fit the final deployment models on all eligible training slides and save the model artifacts and matching feature order.
5. Reproduce the tables, confidence intervals and figures from the validation predictions and recorded live-test logs. Live microscope testing requires compatible hardware and is separate from offline analysis.

## Reproducibility status

The final-model notebook is intended to train models for deployment on the full training dataset. Its current grid-search cells fit the input scaler before grouped cross-validation. That notebook alone does not establish unbiased held-out-slide performance. The independent validation implementation, the residual-focus reference procedure and the complete environment specification must be verified and included in the public release. Data, code and artifacts described above are intended contents, not a claim that every file has already been deposited.

## Ethics and data availability

The study's reported ethical approval reference is **MIRERC049/2024**. Any released human-specimen images or associated data must be de-identified and permitted for public sharing under the applicable ethics approval and consent arrangements. No patient-identifying information should be deposited. Access conditions and the final data licence should be documented with the dataset.

## Limitations

This study evaluates autofocus performance, not malaria detection, cancer classification or clinical diagnostic accuracy. Testing on the gastric tissue specimen also involved a change in objective magnification and numerical aperture; it does not independently establish cross-magnification generalisation. Further validation across microscope units, independent datasets, specimen types and on-device computing environments is required.

## Citation

If you use this work, please cite the associated manuscript:

> Predictive Autofocus for the OpenFlexure Microscope Using Random Forest and Support Vector Regression. Manuscript submitted to *SLAS Technology* (SLASTECH-D-26-00360; under revision).



