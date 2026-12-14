# ML Classification and Atmospheric Profiling of Exoplanet Population Groups

**Author:** Sattik Bhaumik
**Notebook:** `Exoplanet_ML_Pipeline_v12_GPU_Extension.ipynb` (pipeline version 12)
**Language:** Python 3 (Jupyter notebook, made for Google Colab)

This repository holds the code of my capstone project at Minerva University. All of the code sits in one notebook. In essence, the notebook makes a synthetic exoplanet population, trains a chain of machine learning (ML) models on it, and then runs that chain as one meta-model. The meta-model starts from simulated telescope data and goes all the way to the planet parameters, the population class, the interior, the habitability indices and the retrieval of the atmospheric spectrum.

Why a chain and not one big model? We have discovered over 6,000 exoplanets, but most of them only have a radius or a mass, very few have radial velocity data, and even fewer have an atmospheric spectrum. On top of that, the same mass and radius can belong to a rocky planet, a water world or a small gas planet (the mass-radius degeneracy). So I wanted the code to follow the same path that an astronomer follows: detect the planet first, measure what the data allow, and only then classify it and profile its atmosphere, with a calibrated uncertainty at every step.

---

## 1. What the code does

The notebook asks one research question:

> ***How far can a supervised machine learning meta-model classify exoplanets into population groups, and profile their interiors and atmospheres, when every stage gives a calibrated uncertainty?***

The question is about the *limit* of the method, not only about a high accuracy. To answer it, the notebook does the following:

1. **Synthetic population:** It makes the host stars and the planets. Each planet comes from a mixture of two parts: a coverage part (all planet types, even the rare ones, say super-Mercuries and super-puffs) and a realistic part (published occurrence rates). Each planet also gets an importance weight, so the results can still describe the real population.
2. **Synthetic observations:** It observes each system with three detection methods: transit photometry, radial velocity (RV) and astrometry.
3. **Synthetic spectra:** It makes atmospheric spectra with petitRADTRANS.
4. **Real data:** It downloads the NASA Exoplanet Archive catalog and TESS light curves, and uses them for tests and for injection-recovery.
5. **Training:** It trains several candidate models for each stage of the chain.
6. **Selection:** It compares the candidates with 5-fold cross-validation (grouped by host star) and keeps one model per stage.
7. **Chain:** It runs the selected models as one chain on held-out test planets.
8. **Hypotheses:** It tests eight research hypotheses (H1 to H8, plus H4b) with one decision rule. If the whole confidence interval is on the side of the hypothesis, it is supported. If the whole interval is on the other side, it is falsified. If the interval contains the threshold, it is inconclusive.
9. **User mode:** It runs the chain on a planet and an observing plan that you give it.

### What each hypothesis tests

| Hypothesis | What it tests |
|---|---|
| H1 | For planets below 4 Earth radii, does the detection stage cause most (above 50 percent) of the variance in the habitability index PHI? |
| H2 | Is there a TSM value (TSM*) above which a spectrum constrains at least one molecule beyond the prior (information gain above 0.1 nat)? |
| H3 | On real TESS light curves, does mixed training (synthetic plus real) recover the radius ratio better than synthetic-only training? |
| H4 | Does the physics-informed neural network (PINN) beat the best data-driven interior model? |
| H4b | Does H4 still hold when the test radii come from a different radius model (Seager et al. 2007)? |
| H5 | Is the class confusion at least 2 times higher inside 1.6 to 4 Earth radii (the degeneracy region) than outside it? |
| H6 | Does every stage of the chain keep its 68 and 95 percent coverage within 5 percentage points? |
| H7 | Can the slope of the Fulton gap separate its explanations (photoevaporation, core-powered mass loss, gas-poor formation), and does the separation grow toward lower stellar mass? |
| H8 | Are the top-3 candidate groups enriched in a host type other than M dwarfs, beyond chance (permutation test)? |

---

## 2. Structure of the notebook

The notebook has 12 steps and one post-training part (user mode). I kept one rule all the way through: every code cell has a text cell right before it, which gives the purpose, the inputs, the outputs and the method. That way, you can read the notebook like a document and not only run it.

| Step | Title | What it does |
|---|---|---|
| 1 | Load libraries, detect the device, set the seeds | Installs and imports the packages, finds the GPU and sets seed 42. |
| 2 | Variable declaration | Defines the run profiles (`cpu`, `gpu`, `gpu_extension`, `thesis`), the physical constants and the configuration dictionary `CONFIG`. |
| 3.1 | Synthetic data for the three detection methods | Host stars, planets, interior model, population weights, transit light curves, RV series and astrometry epochs. |
| 3.1b | Synthetic atmospheric spectra | Transmission, emission and reflected-light signals from petitRADTRANS (or a fast surrogate for software tests). |
| 3.2 | Observational data | NASA Exoplanet Archive table `pscomppars` and TESS SPOC light curves. A real-versus-synthetic classifier checks how realistic the simulator is. |
| 3.3 | Combine synthetic and observational data | Injects synthetic transits into real light curves and keeps a real-only test set aside. |
| 4 | Train the models of the meta-model | Detection models, class and interior models, and the forward and inverse atmosphere emulators. |
| 5 | Results for each detection method and each atmospheric model | Weighted metrics, calibration, coverage scaling and clustering of the real planets. |
| 6 | Model comparison and selection | Fold-1 comparison, 5-fold grouped cross-validation, final selection and controls. |
| 7 to 11 | The meta-model (chained inference) | One function runs the full chain for one system. The chain then runs on the held-out test planets. |
| 12 | Results | Example report of one planet, model performance, error budget, Fulton-gap scores, candidate groups, hypothesis tests and eight combined figures. |
| Post-training | User mode | You give a planet, a star and an observing plan, and the chain gives a forecast report. |

---

## 3. Models in the meta-model

For every stage I trained more than one model. The reason for this is that no single algorithm works best everywhere (say, a CNN reads a light curve well, while XGBoost is better on a small table of catalog features). The cross-validation in Step 6 then picks the model that holds up best.

| Stage | Task | Candidate models |
|---|---|---|
| Transit detection | Classify "detectable transit" and regress $\log_{10}(R_p/R_*)$ and the logit of the impact parameter | 1D CNN; CNN + bidirectional LSTM + attention; Transformer encoder |
| RV detection | Classify "RV-detectable planet" and regress $\log_{10}K$, $\log_{10}P$ and $e$ | 1D CNN; GRU; XGBoost on 13 periodogram features |
| Astrometry detection | Classify "astrometry-detectable planet" and regress $\log_{10}\alpha$ and $\log_{10}P$ | XGBoost on 8 catalog features; stacked classifier (XGBoost with SMOTE, balanced random forest, GRU and MLP, with a logistic meta-learner); two-branch network (GRU + MLP) |
| Population class | Size class (9), primary composition (3) and detailed composition (9) | XGBoost; multilayer perceptron (MLP) |
| Interior (below 50 Earth masses) | Core mass fraction, water fraction and $\log_{10}$ envelope fraction | XGBoost quantile regressor; MLP with a full-covariance Gaussian head; mixture density network (MDN); physics-informed neural network (PINN) |
| Forward atmosphere emulator | $\theta_{atm}$ to the spectrum of three modes | MLP; Transformer emulator; PCA-compressed MLP (20 components) |
| Inverse atmosphere emulator | Noisy transmission spectrum to the posterior of $\theta_{atm}$ | Random forest (the tree predictions are the samples); neural posterior estimation (masked autoregressive flow, sbi); flow-matching posterior estimation (sbi) |
| Candidate groups | Groups of real planets with a measured mass | Gaussian mixture model; HDBSCAN (UMAP, or PCA, only for the map) |
| Habitability and targets | Indices of each planet | ESI; SEPHI (surrogate form); PHI (surrogate form); TSM and ESM (Kempton et al. 2018); habitable zone of Kopparapu et al. (2014) |

The classes themselves are:
- **Size (9):** Sub-Earth, Earth-size, Super-Earth, Sub-Neptune, Neptune-size and Sub-Saturn (by radius, below 50 Earth masses), then Sub-Jupiter, Jupiter-mass and Super-Jupiter (by mass, above 50 Earth masses).
- **Primary composition (3):** Rock-rich, Water-rich and Gas-rich.
- **Detailed composition (9):** Iron-rich / Super-Mercury, Silicate-rich / Earth-like Rocky, Mixed Iron-Silicate, Rock-Water Mixture, Water/Ice-rich Interior, Ice Giant, Gas Dwarf / Gas-Enveloped, H/He-rich Sub-Saturn and Gas Giant.

A few methods are shared by all the stages:
- **Uncertainty:** Every regressor gives a distribution, not a single number: a Gaussian head with a full covariance, a mixture, or quantiles.
- **Calibration:** Isotonic regression calibrates the class probabilities. A post-hoc scale calibrates the regression widths to 68 percent coverage, and a post-hoc inflation does the same for the inverse posteriors.
- **Weights:** The detection models train with the geometric weight. However, all metrics, calibrations and selections use the evaluation weight (geometric weight times population weight).
- **Selection:** The selection score is the mean validation score with a penalty of one fold standard deviation. Hence, a model that is good on average but jumps around from fold to fold does not win. A corrected resampled t-test (Nadeau and Bengio 2003) then compares the best and the second-best model.
- **Chain:** The law of total variance splits the final variance into the detection, classification and downstream stages. This is basically the error budget of the whole chain.

---

## 4. Simulators and data sources

| Part | Tool | Note |
|---|---|---|
| Transit light curves | batman | Quadratic limb darkening, secondary eclipse, 5 times supersampling |
| Correlated noise | celerite2 | SHO kernel (transit red noise) and rotation kernel (RV activity); AR(1) fallback |
| RV series | radvel | Irregular epochs, jitter and stellar activity |
| Astrometry | My own NumPy Thiele-Innes model | Gaia-like along-scan epochs and a 5-parameter single-star fit |
| Period search | astropy BoxLeastSquares and LombScargle | BLS views for the transit networks, periodogram features for RV |
| Spectra | petitRADTRANS 3 | Correlated-k opacities of H2O, CH4, CO, CO2 and NH3, equilibrium chemistry, 80 layers, 0.6 to 5 micron |
| Simulation-based inference | sbi | NPE and FMPE |
| Real catalog | astroquery | NASA Exoplanet Archive, table `pscomppars` |
| Real light curves | lightkurve | TESS SPOC 2-minute light curves from MAST |

**Note:** Not every part is a physical model yet. Some parts are surrogates, and they carry the tag `SURROGATE` in the code: the interior labels (they stand in for ExoMDN), the reflected-light albedo, the JWST noise (it stands in for PandExo), SEPHI and PHI. Similarly, values that are my judgement carry the tag `JUDGEMENT`, and values that still need a source carry the tag `PROVISIONAL`. I kept these tags on purpose, so that nobody (me included) mistakes a placeholder for a measurement.

---

## 5. Requirements

### 5.1 Software

- Python 3 (the Colab default version works).
- The Colab default packages: NumPy, pandas, matplotlib, SciPy, scikit-learn, XGBoost, PyTorch and astropy.
- The packages that cell 1.1 installs: `batman-package`, `radvel`, `celerite2`, `sbi`, `astroquery`, `lightkurve` and `imbalanced-learn`.
- For petitRADTRANS: `gfortran`, `meson-python`, `ninja`, `exo_k` and `petitRADTRANS` (compiled from source with `--no-build-isolation`).
- Optional: `umap-learn` for the cluster map (else the notebook uses PCA), `pyarrow` for Parquet files (else CSV) and `h5py` for HDF5 files (else compressed npz).

The run that I report used torch `2.14.1+cu130`. I recommend that you record the versions of all packages with each run, since Colab updates its default packages over time.

### 5.2 Hardware

One thing I learnt from my test runs is where the time actually goes. The data generation runs on the CPU cores (petitRADTRANS runs on the CPU only), while the network training runs on the GPU. Hence, the number of CPU cores sets the data-generation time, and the GPU only sets the training time. For example, the `gpu_extension` run had 5 times the data of the `gpu` run and still finished faster, because it had 12 CPU cores instead of 2.

| Profile | Purpose | Systems | Spectra | Tested hardware |
|---|---|---|---|---|
| `cpu` | Trial test (does the code run?) | 6,000 | 5,000 | Colab T4 runtime, 2 CPU cores, surrogate spectra |
| `gpu` | Medium-size test | 12,000 | 10,000 | Colab T4 GPU, 2 CPU cores |
| `gpu_extension` | Large test | 60,000 | 10,000 | Colab NVIDIA L4 GPU, 12 CPU cores |
| `thesis` | Thesis numbers | 100,000 | 20,000 | Not run yet. Use an L4 (or better) runtime with many CPU cores. |

The minimum hardware for a full run is:
- **GPU:** A CUDA GPU is recommended for the `gpu`, `gpu_extension` and `thesis` profiles. The `cpu` profile runs without a GPU.
- **CPU cores:** More cores make the data generation faster, since the chunk loops use one worker process per core.
- **Storage:** About 2.8 GB for the petitRADTRANS input files, plus the saved data, models and figures. The size of these depends on the profile.
- **A stable session:** The `gpu_extension` run took about 13,000 s of printed stage time on the L4 runtime. My estimate for the `thesis` profile is 12 to 15 h on the same runtime. This is an estimate, not a measurement.

**Note:** A local GPU of the RTX 50 series (say, an RTX 5080) needs a PyTorch build with `sm_120` kernels. Cell 1.3 shows a warning if these kernels are missing.

---

## 6. How to run the notebook

### 6.1 On Google Colab (recommended)

1. Open the notebook in Colab.
2. Select *Runtime > Change runtime type* and pick a GPU runtime (T4 or L4). For the `cpu` profile, a CPU runtime is enough.
3. In cell 1.1, set the spectrum generator:
   - `SPECTRUM_GENERATOR = "petitradtrans"` for physical spectra (the thesis setting).
   - `SPECTRUM_GENERATOR = "surrogate"` only for a fast software test.
4. In cell 2.3, set the profile: `FORCE_PROFILE = "cpu"`, `"gpu"`, `"gpu_extension"` or `"thesis"`. Set it to `None` for the automatic choice (`gpu` on a GPU, `cpu` on a CPU).
5. Select *Runtime > Run all*.
6. Accept the Google Drive sign-in window (cell 2.4b). The notebook saves all outputs to `MyDrive/Exoplanet_pipeline`.
7. Wait. After the sign-in, the run needs no input from you.

**First run with petitRADTRANS:** Cell 1.1 compiles petitRADTRANS (5 to 10 min), and cell 3.1b-a downloads about 2.8 GB of opacity and chemistry files to Drive. A later run finds these files and does not download them again.

**If an import fails after cell 1.1:** Select *Runtime > Restart session*, then *Runtime > Run all* again.

### 6.2 If the session stops

1. Click *Reconnect*.
2. Select *Runtime > Run all* again.
3. Accept the Google Drive sign-in window again.

The notebook loads the saved work and continues from the first step that is not finished. It saves the synthetic data in chunks, each trained model, the slow evaluations, each cross-validation part, each chain planet and each Fulton-gap bin. Each saved result also holds the states of the random generators, so a resumed run gives the same numbers as a run that never stopped.

**Caution:**
- Do not change a setting between a stop and the rerun. A changed setting makes a new save folder (the run fingerprint changes), and the run starts again from the beginning.
- A model saved on a GPU runtime does not run on a CPU runtime. Hence, keep the same runtime type.

### 6.3 On a local computer

1. Install Python and the packages of Section 5.1, with a PyTorch build that matches your CUDA version.
2. Install `gfortran` with your system package manager. Then install petitRADTRANS as in cell 1.1.
3. Remove the `!pip` and `!apt-get` lines of cell 1.1 (they are Colab shell commands), or run them in a terminal.
4. Run the notebook in Jupyter. Without Colab, the outputs go to a local folder (cell 2.4b).
5. Set `N_CHUNK_WORKERS` (cell 3.1.1c) to the number of CPU cores that you want to use. One worker gives the same data as many workers, only slower.

### 6.4 User mode

1. Run the full notebook one time, so that the trained models exist.
2. Go to *Post-training (user mode), Step 1*.
3. Edit `USER_INPUT` (period, radius, mass, eccentricity, inclination, stellar mass, radius, temperature, V magnitude and distance) and `USER_PLAN` (baseline, cadence, RV epochs and precision, astrometry epochs and JWST visits).
4. Run that cell and all the cells after it.

If you leave a value out, the notebook uses a default and prints a warning for it. A value outside the training range gets a flag. One more thing to note: the atmosphere output in user mode is a *forecast* of what a telescope could see. It is not a measured composition.

---

## 7. Reproducibility

- **Seed:** 42, for both NumPy and PyTorch.
- **Chunks:** Each data chunk has its own random generator, made from the seed, the stage number and the chunk start. Hence, 1 worker and 12 workers give the same data.
- **Run fingerprint:** The MD5 hash of the profile, `CONFIG` and the seed names the save folder. That way, results of different settings never mix.
- **Record:** `config_record.json` holds the profile, `CONFIG` and the seed log of each run.
- **Profiles:** Only the `thesis` profile gives thesis numbers. The `cpu`, `gpu` and `gpu_extension` profiles are tests, so please record the profile name with every result.

---

## 8. Known limits of the code

I want to be upfront about what this version does not do:
- Each system has one planet or none. The code does not simulate multi-planet systems, evolved hosts, binaries or white dwarfs.
- The atmosphere box prior covers 200 to 2500 K and H2/He-dominated chemistry with five molecules. Ultra-hot and secondary (N2, CO2) atmospheres need new opacities and a new chemistry model.
- RV and astrometry use synthetic data only. The code does not download published RV tables or Gaia epoch astrometry.
- High-resolution cross-correlation and phase-curve modes are not in this version.

---

## 9. Citation and contact

If you use this code, please cite the capstone paper (in preparation) and the packages in Section 4.

Contact: Sattik Bhaumik. ORCID: [0009-0008-1798-1411](https://orcid.org/0009-0008-1798-1411).
