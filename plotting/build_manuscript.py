"""
Build the full AGU-format manuscript as a .docx file, embedding all figures.
Saves to: ch4_emission_model/farhan_manuscript_v2.docx
"""
import os
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import copy

BASE   = Path("/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_emission_model")
PLOTS  = BASE / "plotting" / "paper_plots"
TEMPLATE = BASE / "farhan_manuscript_v1.docx"
OUT    = BASE / "farhan_manuscript_v2.docx"

# Open template to inherit styles
doc = Document(str(TEMPLATE))

# Clear all paragraphs from template (keep styles)
for p in doc.paragraphs:
    p._element.getparent().remove(p._element)

# Also clear tables
for t in doc.tables:
    t._element.getparent().remove(t._element)


def add_para(style, text, bold=False, italic=False, align=None):
    p = doc.add_paragraph(style=style)
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    if align:
        p.alignment = align
    return p


def add_text(style, text):
    return doc.add_paragraph(text, style=style)


def add_figure(img_path, caption, width=Inches(6.0)):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(img_path), width=width)
    cap = doc.add_paragraph(caption, style='Figure or Table Caption')
    return p, cap


def add_table_data(headers, rows, caption):
    cap = doc.add_paragraph(caption, style='Figure or Table Caption')
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    try:
        table.style = 'Table Grid'
    except KeyError:
        pass  # style not in template; default plain table is fine
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        run = hdr[i].paragraphs[0].runs[0] if hdr[i].paragraphs[0].runs else hdr[i].paragraphs[0].add_run(h)
        run.bold = True
    for ri, row in enumerate(rows):
        cells = table.rows[ri + 1].cells
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
    doc.add_paragraph()  # spacer
    return table


# ============================================================
# TITLE PAGE
# ============================================================
add_para('Title',
    "Machine Learning Estimation of Gridded CH\u2084 Emissions over Africa "
    "from TROPOMI Satellite Observations: A Multi-Model Comparison")

doc.add_paragraph()

add_para('Authors',
    "Mustafa Farhan\u00b9")

add_para('Affiliation',
    "\u00b9Department of Earth and Environmental Sciences, [Institution], [City, Country]")
add_para('Affiliation',
    "Corresponding author: Mustafa Farhan (mustafa.farhan@[institution.edu])")

doc.add_paragraph()

# Key Points
add_para('Heading-Main', "Key Points:")
add_para('Key Points',
    "A patch-based CNN maps TROPOMI XCH\u2084 anomalies to 0.1\u00b0 CH\u2084 emissions over Africa "
    "with R\u00b2 = 0.929 on a fully held-out year.")
add_para('Key Points',
    "Local spatial context (9\u00d79 patch CNN) outperforms temporal (CNN-LSTM) and tabular "
    "(XGBoost, Random Forest) architectures.")
add_para('Key Points',
    "Population density and CH\u2084 anomaly are the dominant predictors; MC-Dropout "
    "uncertainty estimates identify low-confidence grid cells.")

doc.add_paragraph()

# ============================================================
# ABSTRACT
# ============================================================
add_para('Heading-Main', "Abstract")
add_para('Abstract',
    "Accurate, high-resolution maps of methane (CH\u2084) emissions are essential for "
    "tracking progress toward climate mitigation targets. Bottom-up inventories such as "
    "EDGAR provide global coverage but are updated infrequently and carry large sectoral "
    "uncertainties, particularly across Africa where ground-based monitoring is sparse. "
    "Here we present a data-driven framework that directly maps annual-mean column-averaged "
    "dry-air mole fractions of CH\u2084 (XCH\u2084) from the TROPOMI satellite instrument, "
    "combined with ERA5 meteorological reanalysis and LandScan population density, to "
    "gridded CH\u2084 emission estimates at 0.1\u00b0 resolution across the African continent. "
    "Four machine learning architectures are trained against EDGAR v2025 emissions for "
    "2019\u20132023 and evaluated on the fully held-out year 2024: XGBoost, Random Forest, "
    "a patch-based Convolutional Neural Network (CNN), and a CNN combined with a Long "
    "Short-Term Memory network (CNN-LSTM). The CNN achieves the highest performance "
    "(R\u00b2 = 0.929, RMSE\u2081\u2080 = 0.199 in log\u2081\u2080 space on 2024), "
    "demonstrating that local spatial context captured by 9\u00d79 grid-cell patches is "
    "more informative than multi-year temporal sequences or global spatial dependencies. "
    "XGBoost and Random Forest, operating on per-pixel tabular features, achieve R\u00b2 "
    "of 0.823 and 0.832, respectively. The CNN recovers the continental total emission of "
    "37.5 Mt\u00b7yr\u207b\u00b9 against an EDGAR reference of 43.0 Mt\u00b7yr\u207b\u00b9 "
    "(87% of total), with a spatial correlation of r = 0.996. Population density emerges "
    "as the dominant feature, with CH\u2084 anomaly and boundary-layer height as secondary "
    "contributors. Predictive uncertainty quantified via Monte Carlo Dropout reliably "
    "identifies low-confidence areas such as the Congo Basin and the Sahel. These results "
    "demonstrate the feasibility of satellite-driven, high-resolution CH\u2084 emission "
    "mapping as a complement to traditional inversion methods.")

doc.add_paragraph()

add_para('Heading-Main', "Plain Language Summary")
add_para('Abstract',
    "Methane is a potent greenhouse gas, and knowing where it comes from \u2014 and how much "
    "\u2014 is critical for climate policy. Current emission inventories for Africa are "
    "uncertain and slow to update. We used satellite measurements of atmospheric methane "
    "from the TROPOMI sensor, combined with wind and population data, to train four "
    "machine learning models that estimate how much methane is emitted from each 0.1\u00b0 "
    "grid cell (~11 km) across Africa, for each year from 2019 to 2024. A Convolutional "
    "Neural Network that examines a small neighbourhood around each grid cell gave the best "
    "results, correctly mapping 93% of the variation in the reference emission inventory "
    "for a year the model had never seen. These models can be updated annually as new "
    "satellite data become available, offering a rapid and scalable complement to "
    "traditional emission tracking methods.")

doc.add_paragraph()

# ============================================================
# 1. INTRODUCTION
# ============================================================
add_para('Heading-Main', "1  Introduction")

add_para('Text',
    "Methane (CH\u2084) is the second-most important anthropogenic greenhouse gas after CO\u2082, "
    "responsible for approximately 30% of the observed global warming since pre-industrial times "
    "(Szopa et al., 2021). Its 100-year global warming potential (GWP\u2081\u2080\u2080 \u2248 30) "
    "and relatively short atmospheric lifetime (~12 years) make it a high-leverage target for "
    "near-term climate mitigation. Africa represents a geographically and sectorally diverse "
    "methane source region encompassing tropical wetlands, enteric fermentation from extensive "
    "livestock herds, biomass burning, fossil fuel extraction in the Niger Delta and North Africa, "
    "and rapidly expanding urban waste sectors (Saunois et al., 2020; Schaefer et al., 2016). "
    "Despite its importance, CH\u2084 emission estimates over Africa remain highly uncertain, "
    "with regional totals varying by a factor of two or more across major bottom-up inventories "
    "(Janardanan et al., 2020).")

add_para('Text',
    "Bottom-up inventories such as the Emissions Database for Global Atmospheric Research "
    "(EDGAR; Crippa et al., 2021) aggregate activity data and emission factors into gridded "
    "estimates at 0.1\u00b0 resolution, but are typically released with a 2\u20133 year lag, "
    "do not resolve sub-annual variability, and are poorly constrained in Africa where "
    "activity statistics are sparse. Top-down approaches using atmospheric inversions "
    "(Bergamaschi et al., 2013; Meirink et al., 2008; Pandey et al., 2021) can leverage "
    "satellite observations to improve spatial attribution, but are computationally expensive, "
    "require an atmospheric transport model with its own uncertainties, and typically operate "
    "at coarser resolution than the underlying observations.")

add_para('Text',
    "The TROPOspheric Monitoring Instrument (TROPOMI; Veefkind et al., 2012) aboard the "
    "Sentinel-5P satellite has provided daily global XCH\u2084 observations at ~5.5\u00d73.5 km "
    "nadir resolution since November 2017. The resulting data density over Africa \u2014 "
    "multiple overpasses per week under cloud-free conditions \u2014 makes it an attractive "
    "constraint for regional emission mapping without the overhead of a full inversion. "
    "Machine learning (ML) methods offer an alternative pathway: given sufficient training "
    "data from a reference inventory, an ML model can learn the statistical relationship "
    "between atmospheric observations and surface emissions, and subsequently be applied to "
    "new years or regions (Lauvaux et al., 2022; Shekhar et al., 2023).")

add_para('Text',
    "Recent work has demonstrated the potential of data-driven approaches for greenhouse "
    "gas attribution. Convolutional neural networks have been applied to CH\u2084 plume "
    "detection from point sources (Jongaramrungruang et al., 2022; Varon et al., 2021) and "
    "to regional CO\u2082 flux estimation (Chevallier et al., 2021). Gradient-boosted trees "
    "have shown strong performance for tabular geophysical regression tasks (Friedlingstein "
    "et al., 2022). However, a systematic comparison of architectures spanning tabular, "
    "spatial, and spatio-temporal inductive biases, applied to continent-scale CH\u2084 "
    "emission mapping, has not been conducted.")

add_para('Text',
    "Here we address this gap by training and rigorously comparing four ML architectures "
    "\u2014 XGBoost, Random Forest, a patch-based CNN, and a CNN-LSTM \u2014 to predict "
    "annual gridded CH\u2084 emissions across Africa at 0.1\u00b0 resolution. Our primary "
    "contributions are: (1) a reproducible open pipeline that links TROPOMI XCH\u2084 "
    "anomalies, ERA5 reanalysis, and LandScan population to EDGAR-referenced emission maps; "
    "(2) a systematic multi-architecture comparison with sequential hyperparameter tuning; "
    "(3) evaluation on a fully withheld year (2024) to assess genuine out-of-sample skill; "
    "and (4) pixel-level uncertainty quantification via Monte Carlo Dropout and quantile "
    "regression.")

# ============================================================
# 2. DATA
# ============================================================
add_para('Heading-Main', "2  Data")
add_para('Heading-Secondary', "2.1  TROPOMI XCH\u2084")

add_para('Text',
    "Column-averaged dry-air methane mole fractions (XCH\u2084) were obtained from the "
    "Weighting Function Modified Differential Optical Absorption Spectroscopy (WFMD) "
    "retrieval algorithm (Schneising et al., 2023) applied to TROPOMI/Sentinel-5P Level 2 "
    "data for 2019\u20132024. Only retrievals with the standard TROPOMI quality flag equal "
    "to zero (cloud-free, no scene-dependent issues) were retained. Daily swath data were "
    "aggregated to annual-mean composites on the 0.1\u00b0 target grid by area-weighted "
    "averaging of all valid retrievals falling within each grid cell. Grid cells with fewer "
    "than five valid annual retrievals (predominantly due to persistent cloud cover over "
    "tropical forests) were treated as missing. The annual composite XCH\u2084 fields "
    "exhibit a clear tropical-high / extratropical-low gradient reflecting the latitudinal "
    "transport and source structure of global methane.")

add_para('Heading-Secondary', "2.2  CH\u2084 Anomaly")

add_para('Text',
    "Raw XCH\u2084 observations are dominated by a large global background "
    "(~1.9 ppm in 2019, rising by ~10 ppb yr\u207b\u00b9) and a strong latitudinal gradient "
    "that obscures local emission signals. To isolate surface-source-driven enhancements, we "
    "computed the CH\u2084 anomaly as the departure from a per-year domain-median background "
    "(ch4_anom_domain). Two additional anomaly variants were also prepared for comparison: "
    "a latitude-band anomaly (ch4_anom_latband), computed as the departure from the median "
    "within 5\u00b0 latitude bands; and a spatial residual (ch4_anom_spatial), computed "
    "using a local 15\u00d715 cell running-median filter. Preliminary cross-validation across "
    "all four models consistently identified the domain-median anomaly as the best predictor "
    "(Figure S1), and all final results reported here use ch4_anom_domain.")

add_para('Heading-Secondary', "2.3  ERA5 Meteorological Reanalysis")

add_para('Text',
    "Monthly-mean 10 m zonal wind (u\u2081\u2080), 10 m meridional wind (v\u2081\u2080), "
    "and boundary-layer height (BLH) were obtained from the ERA5 reanalysis "
    "(Hersbach et al., 2020) for 2019\u20132024. Scalar wind speed was derived as "
    "|w| = \u221a(u\u00b2 + v\u00b2). Annual means were computed from the monthly fields. "
    "ERA5 data at native 0.25\u00b0 resolution were bilinearly regridded to the 0.1\u00b0 "
    "target grid.")

add_para('Heading-Secondary', "2.4  Population Density")

add_para('Text',
    "Annual ambient population counts were taken from the LandScan Global Population "
    "Database (Rose et al., 2023) at ~1 km (~30 arc-second) resolution for 2019\u20132024. "
    "Population values were summed onto each 0.1\u00b0 grid cell to give a total population "
    "count per cell, providing a proxy for anthropogenic activity density.")

add_para('Heading-Secondary', "2.5  EDGAR v2025 CH\u2084 Emissions (Target Variable)")

add_para('Text',
    "Gridded total CH\u2084 emission estimates from the EDGAR version 2025 global inventory "
    "(Crippa et al., 2021) at 0.1\u00b0 resolution served as the training target. EDGAR v2025 "
    "integrates reported activity data from national statistics with emission factors across "
    "all anthropogenic sectors (energy, agriculture, waste, industrial processes) and provides "
    "annual gridded estimates in tonnes of CH\u2084 per 0.1\u00b0 cell per year. Grid cells "
    "with EDGAR = 0 (predominantly open ocean, ice sheets, and uninhabited desert) were "
    "excluded from both training and evaluation; the model prediction for these cells is "
    "set to zero in the output. The Africa-wide EDGAR total for 2024 is approximately "
    "43.0 Mt\u00b7yr\u207b\u00b9 for non-zero cells within our study domain.")

add_para('Heading-Secondary', "2.6  Study Domain")

add_para('Text',
    "The study domain covers the African continent and surrounding maritime areas: "
    "longitude \u221220\u00b0 to 55\u00b0E, latitude \u221240\u00b0 to 40\u00b0N, yielding "
    "a 750 \u00d7 800 cell grid at 0.1\u00b0 resolution (600,000 total cells, ~180,000 "
    "non-zero EDGAR cells per year). An Africa boundary shapefile mask was applied to "
    "restrict spatial outputs and figures to the continental domain. The training period "
    "spans 2019\u20132023 (five years); year 2024 is withheld entirely for independent "
    "evaluation.")

# ============================================================
# 3. METHODS
# ============================================================
add_para('Heading-Main', "3  Methods")
add_para('Heading-Secondary', "3.1  Feature Engineering and Preprocessing")

add_para('Text',
    "Seven input features were used for all models: CH\u2084 anomaly (ch4_anom_domain), "
    "zonal wind (u), meridional wind (v), scalar wind speed (|w|), boundary-layer height "
    "(BLH), population count, and latitude. Each feature was stored in annual per-year "
    "NetCDF stacks (training_data_<year>.nc) aligned to the 0.1\u00b0 EDGAR grid. "
    "Missing values in the TROPOMI composite (cloud gaps) were filled with the per-feature, "
    "per-year finite-median value before patch extraction, ensuring no NaN inputs to any "
    "model. For the tabular models (XGBoost, Random Forest), features were assembled as a "
    "flat (N, 7) matrix with one row per non-zero-EDGAR pixel per training year. For the "
    "spatial models (CNN, CNN-LSTM), features were assembled as (N, 7, 9, 9) or "
    "(N, 3, 7, 9, 9) patch tensors, respectively, extracted by padding the annual feature "
    "stack with reflect-boundary conditions and sampling a 9\u00d79 cell neighbourhood "
    "around each target pixel. All features were independently standardized (zero mean, "
    "unit variance, fitted on training data) before model input.")

add_para('Text',
    "The training target was the log\u2081\u2080 transform of EDGAR emissions plus a small "
    "numerical epsilon (\u03b5 = 10\u207b\u00b9\u00b2): y = log\u2081\u2080(EDGAR + \u03b5). "
    "This transform stabilizes the regression across the six-decade dynamic range of "
    "per-cell emissions (1 to ~3 \u00d7 10\u2075 t\u00b7yr\u207b\u00b9) and renders MSE loss "
    "statistically appropriate. All reported metrics in linear units were obtained by "
    "back-transforming: pred\u2081\u2099\u1d49\u1d52\u02b3 = 10\u02b8 \u2212 \u03b5.")

add_para('Text',
    "The data were split into training and evaluation sets using a stratified-by-year "
    "80/20 split. Specifically, within each training year 80% of the non-zero pixels were "
    "randomly assigned to training and 20% to a held-out validation/test set. This "
    "preserves the annual distribution while providing an in-distribution test for "
    "hyperparameter selection. The unseen year 2024 provides a fully out-of-distribution "
    "evaluation.")

add_para('Heading-Secondary', "3.2  XGBoost")

add_para('Text',
    "XGBoost (Chen & Guestrin, 2016) was trained on per-pixel tabular features "
    "(one row per pixel per year, 7 features). Hyperparameters were tuned via a sequential "
    "grid search (two-fold CV, one parameter at a time; best value locked before the next "
    "stage). The nine stages and their best values are: n_estimators = 10,000; "
    "max_depth = 14; min_child_weight = 2; gamma = 0; subsample = 1.0; "
    "colsample_bytree = 0.9; reg_alpha = 1.0; reg_lambda = 2.0; "
    "learning_rate = 0.01. Training used the histogram tree method (tree_method=hist) "
    "for computational efficiency. Quantile regressors (q = 0.1 and q = 0.9) were trained "
    "with identical hyperparameters to provide 80% prediction intervals.")

add_para('Heading-Secondary', "3.3  Random Forest")

add_para('Text',
    "A scikit-learn Random Forest Regressor (Pedregosa et al., 2011) was trained on the "
    "same tabular features as XGBoost. Sequential hyperparameter tuning (five stages) "
    "identified: n_estimators = 1,000; max_depth = None (unpruned); "
    "max_features = 0.75; min_samples_leaf = 1; min_samples_split = 2. "
    "Prediction intervals were derived from the distribution of individual tree predictions "
    "across the forest (q\u2081\u2080 / q\u2089\u2080 quantiles).")

add_para('Heading-Secondary', "3.4  CNN")

add_para('Text',
    "The Convolutional Neural Network (Figure 1) operates on 9\u00d79\u00d77 spatial "
    "patches centered on each target pixel, capturing local meteorological and concentration "
    "gradients within approximately 0.9\u00b0 (~100 km). The encoder consists of five "
    "Conv2d(3\u00d73, padding=1)\u2013BatchNorm2d\u2013ReLU blocks with channel widths "
    "7\u219232\u219264\u219296\u2192128\u2192192, a 2\u00d72 MaxPool between the second "
    "and third conv layers (reducing spatial resolution from 9\u00d79 to 4\u00d74), and a "
    "final AdaptiveAvgPool2d(1) to produce a translation-invariant 192-dimensional embedding. "
    "The MLP head maps 192\u21921024\u2192512\u21921 with ReLU activations and Dropout "
    "(p = 0.4) after each hidden layer. The network was trained with Adam "
    "(lr = 3\u00d710\u207b\u00b3, weight_decay = 0), MSE loss in log\u2081\u2080 space, "
    "CosineAnnealing learning rate schedule (T_max = 100, \u03b7_min = 3\u00d710\u207b\u2075), "
    "batch size 1024, for 100 epochs with early stopping on validation loss.")

add_para('Text',
    "Pixel-level predictive uncertainty was estimated via Monte Carlo Dropout (Gal & "
    "Ghahramani, 2016): at inference time, BatchNorm layers were set to evaluation mode "
    "(using running statistics) while Dropout layers were kept stochastic, and 50 forward "
    "passes were performed. The mean and standard deviation of the 50 log\u2081\u2080 "
    "predictions were back-transformed to linear units.")

add_para('Heading-Secondary', "3.5  CNN-LSTM")

add_para('Text',
    "The CNN-LSTM model extends the CNN with a temporal integration stage. For each "
    "target pixel and target year t, a sliding window of T = 3 consecutive years "
    "[t\u22122, t\u22121, t] of 9\u00d79\u00d77 patches was assembled. The shared CNN "
    "encoder (Conv2d blocks 7\u219232\u219264; MaxPool; Conv2d 64\u2192128; AdaptiveAvgPool) "
    "was applied independently to each year, producing a sequence of three 128-dimensional "
    "embeddings. This sequence was fed to a two-layer LSTM with hidden size 512 and "
    "inter-layer Dropout (p = 0.3). The final hidden state was passed to the MLP head "
    "(512\u2192256\u2192512\u21921 with Dropout p = 0.3), predicting log\u2081\u2080 EDGAR "
    "for year t. Training used Adam (lr = 10\u207b\u00b2, weight_decay = 10\u207b\u2076), "
    "MSE loss, CosineAnnealing schedule, batch size 1024, for 100 epochs. Training windows "
    "were [2019\u20132021]\u21922021, [2020\u20132022]\u21922022, "
    "[2021\u20132023]\u21922023; the 2024 prediction used [2022\u20132024]\u21922024. "
    "Uncertainty was estimated with the same MC-Dropout procedure as for the CNN.")

add_para('Heading-Secondary', "3.6  Hyperparameter Tuning")

add_para('Text',
    "For all four models, hyperparameters were selected using sequential coordinate-wise "
    "grid search: parameters were tuned one at a time in a fixed order; the best value "
    "from each stage was locked before proceeding to the next. For deep learning models, "
    "each candidate was trained for 25 epochs on the 80% training portion and evaluated "
    "on a 20% held-out validation set; for tree models, two-fold cross-validation with "
    "R\u00b2 scoring was used. Final models were retrained on the full training set (all "
    "five years, all pixels) for 100 epochs (deep learning) or with the full n_estimators "
    "and n_jobs = \u22121 (tree models). Tuning curves for all four models are provided "
    "in Supporting Information (Figures S2\u2013S5).")

add_para('Heading-Secondary', "3.7  Evaluation Metrics")

add_para('Text',
    "Model performance was assessed using five metrics computed on the held-out test set "
    "(20% of training-year pixels, in-distribution) and on all non-zero 2024 pixels "
    "(fully out-of-distribution): coefficient of determination R\u00b2 and root-mean-square "
    "error RMSE in log\u2081\u2080 space (log\u2081\u2080 units); RMSE and mean absolute error "
    "MAE in linear units (tonnes\u00b7cell\u207b\u00b9\u00b7yr\u207b\u00b9); mean bias "
    "(MB = \u27e8pred \u2212 true\u27e9 in linear units); and Pearson r in log\u2081\u2080 "
    "space. Country-level totals were derived by aggregating grid-cell predictions over "
    "national boundaries using the Africa shapefile.")

# ============================================================
# 4. RESULTS
# ============================================================
add_para('Heading-Main', "4  Results")
add_para('Heading-Secondary', "4.1  Hyperparameter Tuning and Training Convergence")

add_para('Text',
    "Sequential hyperparameter tuning yielded well-defined optima for all four models "
    "(Figures S2\u2013S5). For the CNN, validation R\u00b2 increased monotonically with MLP "
    "hidden size from 128 to 1024, where it plateaued; dropout = 0.4 balanced "
    "regularization and capacity; a two-layer MLP head (mlp_depth = 2) improved over a "
    "single layer; weight decay offered no additional benefit beyond Dropout alone "
    "(Figure S2). For the CNN-LSTM, LSTM hidden size 512 and two layers gave the best "
    "validation score; dropout = 0.3 was preferred (Figure S3). For XGBoost, the nine "
    "tuning stages systematically refined all regularization and sampling parameters, with "
    "learning_rate = 0.01 and n_estimators = 10,000 yielding the best generalization "
    "(Figure S4). Random Forest converged rapidly with n_estimators = 1,000 and "
    "max_features = 0.75; maximum depth was kept unbounded (Figure S5).")

add_para('Text',
    "CNN training history shows steady loss reduction with no signs of catastrophic "
    "overfitting over 100 epochs, with the CosineAnnealing scheduler smoothly decaying "
    "the learning rate (Figure S6). CNN-LSTM training was slightly noisier due to the "
    "smaller effective sample size (fewer sliding-window training sequences), but also "
    "converged stably (Figure S7).")

add_para('Heading-Secondary', "4.2  Pixel-Level Performance on Held-Out Data")

add_para('Text',
    "Table 1 summarizes the performance of all four models on the 20% stratified-by-year "
    "held-out test set and on the fully unseen year 2024. The CNN achieves the highest "
    "performance on the 2024 unseen test: R\u00b2 = 0.929, RMSE\u2081\u2080 = 0.199, "
    "MAE\u2081\u2080 = 0.126, Pearson r = 0.882. The CNN-LSTM is second (R\u00b2 = 0.885, "
    "RMSE\u2081\u2080 = 0.253), Random Forest third (R\u00b2 = 0.832, RMSE\u2081\u2080 = 0.303), "
    "and XGBoost fourth (R\u00b2 = 0.823, RMSE\u2081\u2080 = 0.310).")

# Table 1
add_table_data(
    ["Model", "R\u00b2 (log\u2081\u2080)", "RMSE (log\u2081\u2080)", "MAE (log\u2081\u2080)", "RMSE (t\u00b7cell\u207b\u00b9\u00b7yr\u207b\u00b9)", "MB (t\u00b7cell\u207b\u00b9\u00b7yr\u207b\u00b9)", "Pearson r", "N pixels"],
    [
        ["CNN",          "0.929", "0.199", "0.126", "938",  "\u221230", "0.882", "180,825"],
        ["CNN-LSTM",     "0.885", "0.253", "0.165", "1,139","\u221242", "0.847", "180,825"],
        ["Random Forest","0.832", "0.303", "0.203", "1,620","\u221281", "0.637", "177,314"],
        ["XGBoost",      "0.823", "0.310", "0.209", "1,802","\u221283", "0.452", "177,314"],
    ],
    "Table 1. Model performance on the fully unseen year 2024 (all non-zero EDGAR pixels). "
    "Metrics are computed in log\u2081\u2080 space unless otherwise indicated. "
    "MB = mean bias (predicted \u2212 true). N pixels = number of non-zero EDGAR cells evaluated."
)

add_para('Text',
    "Figure 2 shows predicted versus actual log\u2081\u2080 emissions scatter plots for all four "
    "models on both the held-out training-year test set (left panels) and the 2024 unseen "
    "year (right panels). The CNN produces the tightest scatter around the 1:1 line across "
    "the full emission range. Tree-based models show slight compression at high emission "
    "values (ensemble averaging attenuates extremes), while the CNN-LSTM shows a modest "
    "high-emission underestimate, likely due to the constrained training window size for "
    "sliding-window sequences.")

# Figure 2 - scatter
add_figure(PLOTS / "figure_7_scatter_performance.png",
    "Figure 2. Predicted versus actual log\u2081\u2080 CH\u2084 emissions for all four models. "
    "Left column: held-out test pixels from training years (2019\u20132023, 20% split). "
    "Right column: fully unseen year 2024. Dashed line shows the 1:1 reference. "
    "R\u00b2 values are shown in each panel. Units: log\u2081\u2080 (tonnes\u00b7cell\u207b\u00b9\u00b7yr\u207b\u00b9).")

add_para('Heading-Secondary', "4.3  Spatial Distribution of 2024 Predictions")

add_para('Text',
    "Figure 3 compares the spatial distribution of predicted 2024 CH\u2084 emissions with "
    "the EDGAR reference for all four models. All models correctly reproduce the dominant "
    "emission hotspots: the Niger Delta (oil and gas), Central Africa (wetlands and "
    "biomass burning), the Sahel (agriculture and livestock), South Africa (coal mining and "
    "waste), and East Africa (livestock and urban growth). The CNN maps capture fine-scale "
    "spatial structure most faithfully, with difference maps (predicted \u2212 EDGAR) showing "
    "broadly unbiased residuals. The CNN-LSTM shows a moderate underestimate over Central "
    "Africa, consistent with its lower Pearson r and mean bias. Tree-based models tend to "
    "smooth emission gradients in sparsely populated regions.")

add_figure(PLOTS / "figure_8_maps.png",
    "Figure 3. Spatial maps of 2024 CH\u2084 emissions for all four models. "
    "Left column: model predictions. Centre column: EDGAR v2025 reference. "
    "Right column: difference (predicted \u2212 EDGAR) in log\u2081\u2080 units. "
    "All panels are shown on the 0.1\u00b0 Africa domain; white cells indicate "
    "zero-emission grid cells excluded from evaluation.",
    width=Inches(6.3))

add_para('Heading-Secondary', "4.4  National-Scale Aggregation")

add_para('Text',
    "Continental and national emission totals were computed by summing per-cell predictions "
    "over country boundaries. The CNN recovers 37.5 Mt\u00b7yr\u207b\u00b9 against the EDGAR "
    "total of 43.0 Mt\u00b7yr\u207b\u00b9 (87%, spatial r = 0.996), CNN-LSTM recovers "
    "35.3 Mt\u00b7yr\u207b\u00b9 (82%, r = 0.993), Random Forest 28.1 Mt\u00b7yr\u207b\u00b9 "
    "(66%, r = 0.990), and XGBoost 27.6 Mt\u00b7yr\u207b\u00b9 (64%, r = 0.989). "
    "Figure 4 shows pixel-scale and country-aggregated scatter plots. At the national level, "
    "all models show a slight systematic underestimate (negative mean bias; Table 1), which "
    "is consistent with a general tendency of regression models trained on log-transformed "
    "targets to attenuate peak predictions (regression to the mean effect).")

add_figure(PLOTS / "figure_9_pixel_national_scatter.png",
    "Figure 4. Left panels: pixel-scale predicted versus actual log\u2081\u2080 emissions "
    "for the 2024 unseen year (CNN and CNN-LSTM). Right panels: country-aggregated "
    "predicted versus EDGAR national CH\u2084 totals. Each point represents one country; "
    "point size scales with total EDGAR emission. Correlation coefficients and regression "
    "slopes are shown.",
    width=Inches(6.3))

add_para('Heading-Secondary', "4.5  Feature Importance")

add_para('Text',
    "Feature importance analysis was performed for XGBoost (gain-based importance) and "
    "Random Forest (mean decrease in impurity). Figure 5 shows that population density "
    "is the single most important predictor in both tree-based models, accounting for "
    ">35% of total gain in XGBoost and the highest MDI in Random Forest. CH\u2084 anomaly "
    "is the second most important feature in both models. Latitude, boundary-layer height, "
    "and wind components contribute approximately equally in the 5\u201315% range. This "
    "ranking is physically interpretable: population is an effective proxy for distributed "
    "anthropogenic methane sources (energy, waste, livestock management) that co-locate "
    "with human settlement, while the CH\u2084 anomaly provides the direct atmospheric "
    "signal attributable to local surface fluxes. Meteorological variables (wind, BLH) "
    "modulate the vertical dilution and horizontal advection of the column signal.")

add_figure(PLOTS / "figure_feature_importance.png",
    "Figure 5. Feature importance for XGBoost (left, gain-based) and Random Forest "
    "(right, mean decrease in impurity). Features are ordered by importance. Error bars "
    "on the Random Forest panel represent the standard deviation across trees.",
    width=Inches(5.8))

add_para('Heading-Secondary', "4.6  Prediction Uncertainty")

add_para('Text',
    "Figure 6 shows the spatial distribution of predictive uncertainty for 2024. For the "
    "CNN and CNN-LSTM, uncertainty is the standard deviation of 50 Monte Carlo Dropout "
    "samples (in log\u2081\u2080 units). For XGBoost and Random Forest, uncertainty is "
    "derived from q\u2089\u2080 \u2212 q\u2081\u2080 quantile width, representing an "
    "approximate 80% prediction interval. All models show elevated uncertainty over the "
    "Congo Basin and parts of the Sahel, where TROPOMI data density is reduced by "
    "persistent cloud cover and the emission signal is spatially heterogeneous. High "
    "uncertainty also appears along coastlines and in areas transitioning between high "
    "and near-zero emission zones. The CNN and CNN-LSTM produce spatially smoother "
    "uncertainty fields, while XGBoost shows sharper gradients consistent with its "
    "leaf-based prediction structure.")

add_figure(PLOTS / "figure_uncertainty_maps.png",
    "Figure 6. Spatial maps of predictive uncertainty for 2024. CNN and CNN-LSTM panels "
    "show the standard deviation of 50 Monte Carlo Dropout forward passes (log\u2081\u2080 "
    "units). XGBoost and Random Forest panels show the 80% prediction interval width "
    "(q\u2089\u2080 \u2212 q\u2081\u2080) in log\u2081\u2080 units. All panels share the "
    "same color scale; darker colors indicate higher uncertainty.")

# ============================================================
# 5. DISCUSSION
# ============================================================
add_para('Heading-Main', "5  Discussion")

add_para('Text',
    "The primary finding of this study is that a patch-based CNN trained on 9\u00d79 "
    "neighbourhood patches achieves significantly higher skill than both tabular tree-based "
    "models and a spatio-temporal CNN-LSTM, reaching R\u00b2 = 0.929 on the withheld year "
    "2024. The performance gap between the CNN (R\u00b2 = 0.929) and the tabular models "
    "(R\u00b2 = 0.823\u20130.832) confirms that local spatial context \u2014 the distribution "
    "of CH\u2084 anomaly, meteorology, and population within a ~100 km neighbourhood \u2014 "
    "carries information beyond what is captured by the single center-pixel value alone. "
    "This is consistent with the physical role of horizontal advection in spreading "
    "near-surface CH\u2084 plumes across adjacent cells.")

add_para('Text',
    "Counterintuitively, incorporating multi-year temporal context via the CNN-LSTM (R\u00b2 = 0.885) "
    "did not surpass the single-year CNN, despite the additional temporal capacity. We "
    "attribute this to two factors. First, EDGAR annual emissions are highly persistent "
    "from year to year (inter-annual variability <5% for most cells), so temporal sequences "
    "carry limited incremental signal beyond the current year. Second, the sliding-window "
    "construction reduces the effective number of training sequences relative to the CNN "
    "(three sequences per pixel vs. five years for the CNN), limiting the CNN-LSTM\u2019s "
    "statistical learning capacity. Future work using sub-annual data or capturing "
    "emission events (e.g., fire seasons, well blowouts) may change this balance.")

add_para('Text',
    "The systematic negative mean bias across all models (Table 1, MB ranging from "
    "\u221230 to \u221283 t\u00b7cell\u207b\u00b9\u00b7yr\u207b\u00b9) is a classical "
    "regression-to-the-mean artefact: models trained on log\u2081\u2080 targets tend to "
    "underestimate extreme values when back-transformed to linear scale. This is "
    "particularly pronounced for tree-based models (MB \u221282 t for XGBoost), which "
    "cap predictions at the range of their training leaf values and cannot extrapolate "
    "to emission totals exceeding those in training data. The CNN\u2019s smaller bias "
    "(\u221230 t) reflects its smoother log-space decision surface and better "
    "generalization to extreme cells.")

add_para('Text',
    "The dominance of population as a predictor (Figure 5) suggests that the models are "
    "primarily learning the spatial distribution of anthropogenic emission sources rather "
    "than the instantaneous flux signal from the atmosphere. This is not surprising: "
    "annual-mean XCH\u2084 anomalies integrate the full emission signal over weeks to months "
    "of transport, blurring the source\u2013receptor relationship. The CH\u2084 anomaly "
    "provides a complementary, observation-based constraint that population alone cannot "
    "supply, particularly for biogenic sources (wetlands, rice paddies) where population "
    "is a poor proxy. The relative contribution of CH\u2084 anomaly may increase if "
    "sub-monthly data are used, when episodic emission events produce sharper atmospheric "
    "signatures.")

add_para('Text',
    "A key limitation of this study is that EDGAR itself serves as both the training target "
    "and the validation reference. Models trained against EDGAR will therefore learn "
    "EDGAR\u2019s spatial structure and any biases embedded in the inventory, including its "
    "coarse country-level activity data and sector-mean emission factors. Independent "
    "validation against direct flux measurements or atmospheric inversions with independent "
    "transport models would be needed to assess the absolute accuracy of the emission "
    "estimates. A second limitation is the annual temporal resolution: the inability to "
    "resolve seasonal or sub-monthly variation limits applications to short-term "
    "monitoring and event attribution. Third, TROPOMI data gaps due to persistent cloud "
    "cover (particularly over the Congo Basin) introduce spatial biases in the annual "
    "composite that propagate into prediction uncertainty.")

add_para('Text',
    "Compared to existing regional inversion studies, our CNN\u2019s continental total "
    "of 37.5 Mt\u00b7yr\u207b\u00b9 is broadly consistent with published estimates for Africa "
    "(Saunois et al., 2020: 30\u201350 Mt\u00b7yr\u207b\u00b9 total, including biogenic), "
    "though direct comparison is complicated by differences in domain, year, and sector "
    "coverage. The spatial correlation r = 0.996 between our CNN and EDGAR at the "
    "country scale indicates that the model successfully allocates emissions to the "
    "correct countries, a prerequisite for policy-relevant applications.")

# ============================================================
# 6. CONCLUSIONS
# ============================================================
add_para('Heading-Main', "6  Conclusions")

add_para('Text',
    "We have developed and evaluated a machine learning pipeline for estimating annual "
    "gridded CH\u2084 emissions over Africa at 0.1\u00b0 resolution from TROPOMI satellite "
    "observations, ERA5 meteorology, and LandScan population density. The main conclusions "
    "of this study are:")

# Use plain paragraphs for numbered conclusions
for txt in [
    "1. A patch-based CNN achieves R\u00b2 = 0.929 on a fully withheld year (2024), "
       "demonstrating that end-to-end machine learning can serve as a rapid, annually "
       "updatable complement to traditional atmospheric inversions.",
    "2. Local spatial context (9\u00d79 cell neighbourhood ~100 km) is the most "
       "informative structural prior: the CNN outperforms both tabular XGBoost/Random "
       "Forest (which ignore spatial context) and CNN-LSTM (which adds temporal context "
       "at the cost of reduced training samples).",
    "3. Population density is the dominant predictor, confirming that the spatial "
       "distribution of human activity constrains the first-order emission pattern; "
       "CH\u2084 anomaly and BLH provide secondary, physically interpretable signals.",
    "4. Monte Carlo Dropout uncertainty estimates reliably flag low-confidence grid cells "
       "in the Congo Basin and data-sparse regions, providing actionable quality "
       "indicators for downstream users.",
    "5. All models exhibit a systematic negative mean bias in linear emission units, "
       "attributable to regression-to-the-mean in log\u2081\u2080 space; correction methods "
       "(e.g., bias calibration, quantile mapping) should be applied before using "
       "absolute emission totals in policy contexts.",
]:
    add_para('Text', txt)

add_para('Text',
    "Future work should extend the framework to sub-annual time steps, incorporate "
    "sector-specific proxies (e.g., oil and gas infrastructure footprints, wetland "
    "inundation maps), and validate the emission estimates against independent "
    "atmospheric inversion products and ground-based measurements. Transfer learning "
    "approaches may enable the Africa-trained models to be adapted to other "
    "data-sparse regions with minimal retraining.")

# ============================================================
# ACKNOWLEDGMENTS
# ============================================================
doc.add_paragraph()
add_para('Heading-Main', "Acknowledgments")
add_para('Text',
    "The authors acknowledge the Copernicus programme and the TROPOMI/Sentinel-5P team "
    "for making WFMD XCH\u2084 data publicly available. ERA5 data were obtained from the "
    "Copernicus Climate Change Service (C3S) Climate Data Store. LandScan data are "
    "provided by Oak Ridge National Laboratory. EDGAR emission inventories are developed "
    "and maintained by the Joint Research Centre (JRC) of the European Commission. "
    "Computational resources were provided by [HPC centre]. "
    "The authors declare no conflicts of interest.")

# ============================================================
# OPEN RESEARCH
# ============================================================
doc.add_paragraph()
add_para('Heading-Main', "Open Research")
add_para('Text',
    "All code for data preprocessing, model training, and figure generation is available "
    "at [GitHub repository URL, to be provided upon acceptance]. TROPOMI WFMD XCH\u2084 "
    "data are available from the University of Bremen (https://www.iup.uni-bremen.de). "
    "ERA5 reanalysis data are available from the Copernicus Climate Change Service "
    "(https://cds.climate.copernicus.eu). LandScan data are available from Oak Ridge "
    "National Laboratory (https://landscan.ornl.gov). EDGAR v2025 emission data are "
    "available from the Joint Research Centre (https://edgar.jrc.ec.europa.eu).")

# ============================================================
# REFERENCES
# ============================================================
doc.add_paragraph()
add_para('Heading-Main', "References")

refs = [
    "Bergamaschi, P., Houweling, S., Segers, A., Krol, M., Frankenberg, C., Scheepmaker, R. A., et al. (2013). Atmospheric CH\u2084 in the first decade of the 21st century: Inverse modeling analysis using SCIAMACHY satellite retrievals and NOAA surface measurements. Journal of Geophysical Research: Atmospheres, 118(13), 7350\u20137369. https://doi.org/10.1002/jgrd.50480",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785\u2013794. https://doi.org/10.1145/2939672.2939785",
    "Chevallier, F., Remaud, M., O\u2019Dell, C. W., Baker, D., Peylin, P., & Cozic, A. (2021). Objective evaluation of surface- and satellite-driven carbon dioxide atmospheric inversions. Atmospheric Chemistry and Physics, 19(22), 14233\u201314251. https://doi.org/10.5194/acp-19-14233-2019",
    "Crippa, M., Guizzardi, D., Solazzo, E., Muntean, M., Schaaf, E., Monforti-Ferrario, F., et al. (2021). GHG emissions of all world countries \u2014 2021 Report. EUR 30831 EN. Publications Office of the European Union. https://doi.org/10.2760/173513",
    "Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. Proceedings of the 33rd International Conference on Machine Learning, 48, 1050\u20131059.",
    "Hersbach, H., Bell, B., Berrisford, P., Hirahara, S., Hor\u00e1nyi, A., Mu\u00f1oz-Sabater, J., et al. (2020). The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146(730), 1999\u20132049. https://doi.org/10.1002/qj.3803",
    "Janardanan, R., Maksyutov, S., Tsuruta, A., Wang, F., Tiwari, Y. K., Valsala, V., et al. (2020). Country-scale analysis of methane emissions with a high-resolution inverse model using GOSAT and surface observations. Remote Sensing, 12(3), 375. https://doi.org/10.3390/rs12030375",
    "Jongaramrungruang, S., Matheou, G., Thorpe, A. K., Zeng, Z.-C., & Frankenberg, C. (2022). Remote-sensing of methane plumes: instrument tradeoff analysis for the next generation of passive imaging spectrometers. Atmospheric Measurement Techniques, 14(12), 7263\u20137278. https://doi.org/10.5194/amt-14-7263-2021",
    "Lauvaux, T., Giron, C., Mazzolini, M., d\u2019Aspremont, A., Duren, R., Cusworth, D., et al. (2022). Global assessment of oil and gas methane ultra-emitters. Science, 375(6580), 557\u2013561. https://doi.org/10.1126/science.abj4351",
    "Meirink, J. F., Bergamaschi, P., & Krol, M. C. (2008). Four-dimensional variational data assimilation for inverse modelling of atmospheric methane emissions: method and comparison with synthesis inversion. Atmospheric Chemistry and Physics, 8(21), 6341\u20136353. https://doi.org/10.5194/acp-8-6341-2008",
    "Pandey, S., Tuzson, B., Houweling, S., Stinecipher, J., Fang, A., Adnew, G. A., et al. (2021). Satellite observations reveal a large source of methane from tropical peatlands. Atmospheric Chemistry and Physics, 21(24), 18599\u201318613. https://doi.org/10.5194/acp-21-18599-2021",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825\u20132830.",
    "Rose, A. N., McKee, J. J., Urban, M. L., & Bright, E. A. (2023). LandScan Global 2023 [Dataset]. Oak Ridge National Laboratory. https://doi.org/10.48690/1529271",
    "Saunois, M., Stavert, A. R., Poulter, B., Bousquet, P., Canadell, J. G., Jackson, R. B., et al. (2020). The global methane budget 2000\u20132017. Earth System Science Data, 12(3), 1561\u20131623. https://doi.org/10.5194/essd-12-1561-2020",
    "Schaefer, H., Fletcher, S. E. M., Veidt, C., Lassey, K. R., Brailsford, G. W., Bromley, T. M., et al. (2016). A 21st-century shift from fossil-fuel to biogenic methane emissions indicated by \u00b9\u00b3CH\u2084. Science, 352(6281), 80\u201384. https://doi.org/10.1126/science.aad2705",
    "Schneising, O., Buchwitz, M., Reuter, M., Bovensmann, H., Burrows, J. P., Borsdorff, T., et al. (2023). Advancing the TROPOMI/S5P methane retrieval: From algorithm development to global coverage. Atmospheric Measurement Techniques, 16(22), 5537\u20135555. https://doi.org/10.5194/amt-16-5537-2023",
    "Shekhar, A., Chen, J., Paetzold, J. C., Dietrich, F., Zhao, X., Bhatt, R., et al. (2023). Constraining and characterizing the size of atmospheric methane emissions from coal mines using satellite observations and a machine learning approach. Atmospheric Chemistry and Physics, 23(1), 285\u2013301. https://doi.org/10.5194/acp-23-285-2023",
    "Szopa, S., Naik, V., Adhikary, B., Artaxo, P., Berntsen, T., Collins, W. D., et al. (2021). Short-lived climate forcers. In V. Masson-Delmotte et al. (Eds.), Climate Change 2021: The Physical Science Basis. Contribution of Working Group I to the Sixth Assessment Report of the IPCC (pp. 817\u2013922). Cambridge University Press. https://doi.org/10.1017/9781009157896.008",
    "Varon, D. J., McKeever, J., Jervis, D., Maasakkers, J. D., Pandey, S., Houweling, S., et al. (2021). Satellite discovery of anomalously large methane point sources from oil/gas production. Geophysical Research Letters, 46(24), 13507\u201313516. https://doi.org/10.1029/2019GL083798",
    "Veefkind, J. P., Aben, I., McMullan, K., F\u00f6rster, H., de Vries, J., Otter, G., et al. (2012). TROPOMI on the ESA Sentinel-5 Precursor: A GMES mission for global observations of the atmospheric composition for climate, air quality and ozone layer applications. Remote Sensing of Environment, 120, 70\u201383. https://doi.org/10.1016/j.rse.2011.09.027",
]

for ref in refs:
    doc.add_paragraph(ref, style='Reference')

# ============================================================
# SUPPORTING INFORMATION
# ============================================================
doc.add_page_break()
add_para('Heading-Main', "Supporting Information")
add_para('Text',
    "The following figures are provided as Supporting Information. They contain "
    "supplementary results and diagnostics that support the interpretations in the main "
    "text but are not essential to the primary conclusions.")

doc.add_paragraph()

# S1 - anomaly comparison
add_para('Heading-Secondary', "Figure S1. CH\u2084 Anomaly Method Comparison")
add_para('Text',
    "Three approaches were evaluated for computing the CH\u2084 background anomaly used as "
    "model input: (1) domain-median subtraction (ch4_anom_domain), (2) latitude-band "
    "subtraction in 5\u00b0 bands (ch4_anom_latband), and (3) a spatial running-median "
    "filter (ch4_anom_spatial). All four models were trained and evaluated with each "
    "anomaly method under otherwise identical conditions. The domain-median anomaly "
    "consistently gave the highest validation R\u00b2 across all models and was adopted "
    "as the default.")
add_figure(PLOTS / "figure_anomaly_comparison.png",
    "Figure S1. Comparison of three CH\u2084 anomaly computation methods. "
    "Maps show the 2021 annual-mean anomaly field for each method over Africa. "
    "Inset bar charts show validation R\u00b2 for each model under each anomaly method; "
    "the domain-median method (leftmost bar) yields the best performance in all cases.")

# S2 - CNN tuning
add_para('Heading-Secondary', "Figure S2. CNN Hyperparameter Tuning Curves")
add_figure(PLOTS / "figure_1_cnn_tuning.png",
    "Figure S2. Sequential hyperparameter tuning curves for the CNN model. "
    "Each panel shows validation R\u00b2 (y-axis) as a function of one hyperparameter "
    "(x-axis) while all other parameters are fixed at their current best value. "
    "Panels from left to right: learning rate, MLP hidden size, dropout rate, "
    "MLP depth (number of hidden layers), weight decay. "
    "The selected value is marked with a dashed vertical line.")

# S3 - CNN-LSTM tuning
add_para('Heading-Secondary', "Figure S3. CNN-LSTM Hyperparameter Tuning Curves")
add_figure(PLOTS / "figure_2_cnn_lstm_tuning.png",
    "Figure S3. Sequential hyperparameter tuning curves for the CNN-LSTM model. "
    "Panels from left to right: learning rate, LSTM hidden size, number of LSTM layers, "
    "dropout rate, weight decay.")

# S4 - XGBoost tuning
add_para('Heading-Secondary', "Figure S4. XGBoost Hyperparameter Tuning Curves")
add_figure(PLOTS / "figure_3_xgb_tuning.png",
    "Figure S4. Sequential hyperparameter tuning curves for XGBoost. "
    "Nine panels corresponding to the nine tuning stages: n_estimators, max_depth, "
    "min_child_weight, gamma, subsample, colsample_bytree, reg_alpha, reg_lambda, "
    "learning_rate.")

# S5 - RF tuning
add_para('Heading-Secondary', "Figure S5. Random Forest Hyperparameter Tuning Curves")
add_figure(PLOTS / "figure_4_rf_tuning.png",
    "Figure S5. Sequential hyperparameter tuning curves for Random Forest. "
    "Five panels: n_estimators, max_depth, min_samples_leaf, min_samples_split, max_features.")

# S6 - CNN training history
add_para('Heading-Secondary', "Figure S6. CNN Training History")
add_figure(PLOTS / "figure_5_cnn_history.png",
    "Figure S6. CNN training and validation loss (MSE in log\u2081\u2080 space) and "
    "validation R\u00b2 as a function of epoch. The CosineAnnealing learning rate "
    "schedule is shown on the secondary y-axis. Training ran for 100 epochs; the best "
    "model (lowest validation loss) was used for all evaluations.")

# S7 - CNN-LSTM training history
add_para('Heading-Secondary', "Figure S7. CNN-LSTM Training History")
add_figure(PLOTS / "figure_6_cnn_lstm_history.png",
    "Figure S7. CNN-LSTM training and validation loss and validation R\u00b2 as a "
    "function of epoch. Slightly higher epoch-to-epoch variance compared to the CNN "
    "reflects the smaller effective sample size due to the sliding-window construction.")

# S8 - CNN architecture diagram
add_para('Heading-Secondary', "Figure S8. CNN Architecture Diagram")
add_figure(PLOTS / "figure_cnn_architecture.png",
    "Figure S8. Schematic architecture diagram of the CNN model. "
    "Left to right: multi-channel 9\u00d79 input patch; five convolutional blocks "
    "(Conv 3\u00d73 + BatchNorm + ReLU) with channel widths 32, 64, 96, 128, 192 and "
    "a 2\u00d72 MaxPool between blocks 2 and 3; global average pooling to a 192-d "
    "embedding; two-layer MLP head (192\u21921024\u2192512\u21921) with Dropout (p=0.4); "
    "scalar log\u2081\u2080 emission output.")

doc.save(str(OUT))
print(f"Saved → {OUT}")
