# ML Classification and Atmospheric Profiling of Exoplanet Population Groups

**Author:** Sattik Bhaumik
**Notebook:** `Exoplanet_ML_Pipeline_v12_GPU_Extension.ipynb` (pipeline version 12)
**Language:** Python 3 (Jupyter notebook, made for Google Colab)

This repository holds the code of my capstone project. The code is one notebook. The notebook makes a synthetic exoplanet population, trains a chain of machine-learning models on it, and uses the chain as one meta-model. The meta-model goes from simulated telescope data to the planet parameters, the population class, the interior, the habitability indices and the atmosphere.

This page tells you what the code does and how to run it. It does not give results.

---

## 1. What the code does

The notebook asks one research question: how far can a supervised machine-learning meta-model classify exoplanets into population groups, and profile their interiors and atmospheres, when every stage gives a calibrated uncertainty?

To answer this question, the notebook does these steps:

1. It makes a synthetic population of host stars and planets. Each planet comes from a mixture of two parts: a coverage part (all planet types, also rare ones) and a realistic part (published occurrence rates). Each planet gets an importance weight, so the results can describe the real population.
2. It makes synthetic observations of each system with three detection methods: transit photometry, radial velocity (RV) and astrometry.
3. It makes synthetic atmospheric spectra with petitRADTRANS.
4. It downloads real data: the NASA Exoplanet Archive catalog and TESS light curves. It uses the real data for tests and for injection-recovery.
5. It trains many candidate models for each stage of the chain.
6. It compares the candidates with 5-fold cross-validation, grouped by host star, and selects one model per stage.
7. It runs the selected models as one chain on held-out test planets.
8. It tests eight research hypotheses (H1 to H8, plus H4b) with one decision rule.
9. In user mode, it runs the chain on a planet and an observing plan that you give.

---

## 2. Structure of the notebook

The notebook has 12 steps and one post-training part. Each code cell has a text cell before it. The text cell gives the purpose, the inputs, the outputs and the method.

| Step | Title | What it does |
|---|---|---|
| 1 | Load libraries, detect the device, set the seeds | Installs the packages, imports them, finds the GPU, sets seed 42. |
| 2 | Variable declaration | Defines the run profiles (`cpu`, `gpu`, `gpu_extension`, `thesis`), the physical constants and the configuration dictionary `CONFIG`. |
| 3.1 | Synthetic data for the three detection methods | Host stars, planets, interior model, population weights, transit light curves, RV series, astrometry epochs. |
| 3.1b | Synthetic atmospheric spectra | Transmission, emission and reflected-light signals from petitRADTRANS (or a fast surrogate for software tests). |
| 3.2 | Observational data | NASA Exoplanet Archive table `pscomppars` and TESS SPOC light curves. A real-versus-synthetic classifier tests the realism of the simulator. |
| 3.3 | Combine synthetic and observational data | Injects synthetic transits into real light curves. Keeps a real-only test set. |
| 4 | Train the models of the meta-model | Detection models, class and interior models, forward and inverse atmosphere emulators. |
| 5 | Results for each detection method and each atmospheric model | Weighted metrics, calibration, coverage scaling, clustering of real planets. |
| 6 | Model comparison and selection | Fold-1 comparison, 5-fold grouped cross-validation, final selection, controls. |
| 7 to 11 | The meta-model (chained inference) | One function runs the full chain for one system. The chain runs on the held-out test planets. |
| 12 | Results | Example report, model performance, error budget, Fulton-gap scores, candidate groups, hypothesis tests, eight combined figures. |
| Post-training | User mode | You give a planet, a star and an observing plan. The chain gives a forecast report. |

---

## 3. Models in the meta-model

| Stage | Task | Candidate models |
|---|---|---|
| Transit detection | Classify "detectable transit" and regress $\log_{10}(R_p/R_*)$ and logit of the impact parameter | 1D CNN; CNN + bidirectional LSTM + attention; Transformer encoder |
| RV detection | Classify "RV-detectable planet" and regress $\log_{10}K$, $\log_{10}P$, $e$ | 1D CNN; GRU; XGBoost on 13 periodogram features |
| Astrometry detection | Classify "astrometry-detectable planet" and regress $\log_{10}\alpha$, $\log_{10}P$ | XGBoost on 8 catalog features; stacked classifier (XGBoost with SMOTE, balanced random forest, GRU, MLP, logistic meta-learner); two-branch network (GRU + MLP) |
| Population class | Size class (9), primary composition (3), detailed composition (9) | XGBoost; multilayer perceptron (MLP) |
| Interior | Core mass fraction, water fraction, $\log_{10}$ envelope fraction | XGBoost quantile regressor; MLP with a full-covariance Gaussian head; mixture density network (MDN); physics-informed neural network (PINN) |
| Forward atmosphere emulator | $\theta_{atm}$ to the spectrum of three modes | MLP; Transformer emulator; PCA-compressed MLP (20 components) |
| Inverse atmosphere emulator | Noisy transmission spectrum to the posterior of $\theta_{atm}$ | Random forest (tree predictions as samples); neural posterior estimation (masked autoregressive flow, sbi); flow-matching posterior estimation (sbi) |
| Candidate groups | Groups of real planets with a measured mass | Gaussian mixture model; HDBSCAN (UMAP or PCA only for the map) |
| Habitability and targets | Indices of each planet | ESI; SEPHI (surrogate form); PHI (surrogate form); TSM and ESM (Kempton et al. 2018); Kopparapu et al. (2014) habitable zone |

Shared methods:

- **Uncertainty.** Every regressor gives a distribution: a Gaussian head with a full covariance, a mixture, or quantiles.
- **Calibration.** Isotonic regression calibrates the class probabilities. A post-hoc scale calibrates the regression widths to 68 percent coverage. A post-hoc inflation calibrates the inverse posteriors.
- **Weights.** The detection models train with the geometric weight. All metrics, calibrations and selections use the evaluation weight (geometric weight times population weight).
- **Selection.** The selection score is the mean validation score with a penalty of one fold standard deviation. A corrected resampled t-test (Nadeau and Bengio 2003) compares the best and the second model.
- **Chain.** The law of total variance splits the final variance into the detection, classification and downstream stages.

---

## 4. Simulators and data sources

| Part | Tool | Note |
|---|---|---|
| Transit light curves | batman | Quadratic limb darkening, secondary eclipse, 5 times supersampling |
| Correlated noise | celerite2 | SHO kernel (transit red noise), rotation kernel (RV activity); AR(1) fallback |
| RV series | radvel | Irregular epochs, jitter, activity |
| Astrometry | Own NumPy Thiele-Innes model | Gaia-like along-scan epochs and a 5-parameter single-star fit |
| Period search | astropy BoxLeastSquares and LombScargle | BLS views for the transit networks, periodogram features for RV |
| Spectra | petitRADTRANS 3 | Correlated-k opacities of H2O, CH4, CO, CO2 and NH3, equilibrium chemistry, 80 layers, 0.6 to 5 micron |
| Simulation-based inference | sbi | NPE and FMPE |
| Real catalog | astroquery | NASA Exoplanet Archive, table `pscomppars` |
| Real light curves | lightkurve | TESS SPOC 2-minute light curves from MAST |

**CAUTION:** Some parts are surrogates. They have the tag `SURROGATE` in the code: the interior labels (they stand in for ExoMDN), the reflected-light albedo, the JWST noise (it stands in for PandExo), SEPHI and PHI. Values that are a judgement have the tag `JUDGEMENT`. Values that still need a source have the tag `PROVISIONAL`.

---

## 5. Requirements

### 5.1 Software

- Python 3 (the Colab default version works).
- The Colab default packages: NumPy, pandas, matplotlib, SciPy, scikit-learn, XGBoost, PyTorch, astropy.
- Packages that cell 1.1 installs: `batman-package`, `radvel`, `celerite2`, `sbi`, `astroquery`, `lightkurve`, `imbalanced-learn`.
- For petitRADTRANS: `gfortran`, `meson-python`, `ninja`, `exo_k` and `petitRADTRANS` (compiled from source with `--no-build-isolation`).
- Optional: `umap-learn` for the cluster map (else the notebook uses PCA), `pyarrow` for Parquet files (else CSV), `h5py` for HDF5 files (else compressed npz).

The run that I report used torch `2.14.1+cu130`. Record the versions of all packages with each run.

### 5.2 Hardware

The data generation runs on the CPU cores. petitRADTRANS runs on the CPU only. The network training runs on the GPU when one is available. The number of CPU cores therefore sets the data-generation time, and the GPU sets the training time.

| Profile | Purpose | Systems | Spectra | Tested hardware |
|---|---|---|---|---|
| `cpu` | Trial test (does the code run?) | 6 000 | 5 000 | Colab, 2 CPU cores (a T4 runtime also works) |
| `gpu` | Medium-size test | 12 000 | 10 000 | Colab T4 GPU, 2 CPU cores |
| `gpu_extension` | Large test | 60 000 | 10 000 | Colab NVIDIA L4 GPU, 12 CPU cores |
| `thesis` | Thesis numbers | 100 000 | 20 000 | Not run yet. Use an L4 (or better) runtime with many CPU cores. |

Minimum hardware for a full run:

- A CUDA GPU is recommended for the `gpu`, `gpu_extension` and `thesis` profiles. The `cpu` profile runs without a GPU.
- More CPU cores make the data generation faster. The chunk loops use one worker process per core.
- Storage: about 2.8 GB for the petitRADTRANS input files, plus the saved data, models and figures. The size of these depends on the profile.
- A stable session. The `gpu_extension` run took about 13 000 s of printed stage time on the L4 runtime. My estimate for the `thesis` profile is 12 to 15 h on the same runtime. This is an estimate, not a measurement.

**NOTE:** A local GPU of the RTX 50 series (for example an RTX 5080) needs a PyTorch build with `sm_120` kernels. Cell 1.3 shows a warning if these kernels are missing.

---

## 6. How to run the notebook

### 6.1 On Google Colab (recommended)

1. Open the notebook in Colab.
2. Select *Runtime > Change runtime type*. Select a GPU runtime (T4 or L4). For the `cpu` profile, a CPU runtime is sufficient.
3. In cell 1.1, set the spectrum generator:
   - `SPECTRUM_GENERATOR = "petitradtrans"` for physical spectra (thesis setting).
   - `SPECTRUM_GENERATOR = "surrogate"` for a fast software test only.
4. In cell 2.3, set the profile: `FORCE_PROFILE = "cpu"`, `"gpu"`, `"gpu_extension"` or `"thesis"`. Set `None` for the automatic choice (`gpu` on a GPU, `cpu` on a CPU).
5. Select *Runtime > Run all*.
6. Accept the Google Drive sign-in window (cell 2.4b). The notebook saves all outputs to `MyDrive/Exoplanet_pipeline`.
7. Wait. After the sign-in, the run needs no input.

**First run with petitRADTRANS.** Cell 1.1 compiles petitRADTRANS (5 to 10 min). Cell 3.1b-a downloads about 2.8 GB of opacity and chemistry files to Drive. A later run finds the files and does not download them again.

**If an import fails after cell 1.1.** Select *Runtime > Restart session*. Then select *Runtime > Run all* again.

### 6.2 If the session stops

1. Click *Reconnect*.
2. Select *Runtime > Run all* again.
3. Accept the Google Drive sign-in window again.

The notebook loads the saved work and continues from the first step that is not finished. It saves the synthetic data in chunks, each trained model, the slow evaluations, each cross-validation part, each chain planet and each Fulton-gap bin. Each saved result also holds the states of the random generators, so a resumed run gives the same numbers as a run without a stop.

**CAUTION:**
- Do not change a setting between a stop and the rerun. A changed setting makes a new save folder (the run fingerprint changes), and the run starts again from the beginning.
- A model saved on a GPU runtime does not run on a CPU runtime. Keep the same runtime type.

### 6.3 On a local computer

1. Install Python and the packages of Section 5.1. Install a PyTorch build that matches your CUDA version.
2. Install `gfortran` with your system package manager. Then install petitRADTRANS as in cell 1.1.
3. Remove the `!pip` and `!apt-get` lines of cell 1.1 (they are Colab shell commands), or run them in a terminal.
4. Run the notebook in Jupyter. Without Colab, the outputs go to a local folder (cell 2.4b).
5. Set `N_CHUNK_WORKERS` (cell 3.1.1c) to the number of CPU cores that you want to use. One worker gives the same data as many workers.

### 6.4 User mode

1. Run the full notebook one time, so that the trained models exist.
2. Go to *Post-training (user mode), Step 1*.
3. Edit `USER_INPUT` (period, radius, mass, eccentricity, inclination, stellar mass, radius, temperature, V magnitude, distance) and `USER_PLAN` (baseline, cadence, RV epochs and precision, astrometry epochs, JWST visits).
4. Run that cell and all cells after it.

Missing values get defaults, and the notebook prints a warning for each default. Values outside the training range get a flag. The atmosphere output in user mode is a forecast of what a telescope could see. It is not a measured composition.

---

## 7. Reproducibility

- The seed is 42 for NumPy and PyTorch.
- Each data chunk has its own random generator, made from the seed, the stage number and the chunk start. So 1 worker and 12 workers give the same data.
- The run fingerprint (MD5 of the profile, `CONFIG` and the seed) names the save folder. Results of different settings never mix.
- `config_record.json` holds the profile, `CONFIG` and the seed log of each run.
- Only the `thesis` profile gives thesis numbers. The `cpu`, `gpu` and `gpu_extension` profiles are tests. Record the profile name with every result.

---

## 8. Known limits of the code

- Each system has one planet or none. The code does not simulate multi-planet systems, evolved hosts, binaries or white dwarfs.
- The atmosphere box prior covers 200 to 2500 K and H2/He-dominated chemistry with five molecules. Ultra-hot and secondary (N2, CO2) atmospheres need new opacities and a new chemistry model.
- RV and astrometry use synthetic data only. The code does not download published RV tables or Gaia epoch astrometry.
- High-resolution cross-correlation and phase-curve modes are not in this version.

---

## 9. Citation and contact

If you use this code, cite the capstone paper (in preparation) and the packages in Section 4.

Contact: Sattik Bhaumik. ORCID: 0009-0008-1798-1411.
