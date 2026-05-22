"""
Build a PowerPoint deck for the CH4 emission modeling work.
Embeds all figures from plotting/paper_plots/.
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

BASE   = "/home/mustafa.farhan/lustre/aq_model-z5xz2cq4sae/users/mustafa.farhan/models/ch4_emission_model"
PLOTS  = f"{BASE}/plotting/paper_plots"
OUT    = f"{BASE}/plotting/CH4_emission_modeling.pptx"

# 16:9 widescreen
prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height

NAVY   = RGBColor(0x0B, 0x3D, 0x91)
BLUE   = RGBColor(0x1F, 0x6F, 0xEB)
GREEN  = RGBColor(0x15, 0x57, 0x24)
GRAY   = RGBColor(0x66, 0x66, 0x66)
LIGHT  = RGBColor(0xF6, 0xF8, 0xFA)
DARK   = RGBColor(0x22, 0x22, 0x22)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT = RGBColor(0x2E, 0xA0, 0x43)

BLANK = prs.slide_layouts[6]


def add_textbox(slide, left, top, width, height, text, *,
                size=14, bold=False, color=DARK, align=PP_ALIGN.LEFT,
                font="Calibri", anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    if isinstance(text, str):
        lines = [text]
    else:
        lines = text
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, *,
                size=16, color=DARK, font="Calibri", line_spacing=1.15):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = line_spacing
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = "•  " + item
        run.font.name = font
        run.font.size = Pt(size)
        run.font.color.rgb = color
    return tb


def add_bar(slide, color=NAVY, height=Inches(0.55)):
    """Top header bar."""
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, height)
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def add_title_bar(slide, title, *, subtitle=None):
    add_bar(slide, NAVY, Inches(0.85))
    add_textbox(slide, Inches(0.4), Inches(0.13), SW - Inches(0.8), Inches(0.6),
                title, size=26, bold=True, color=WHITE, font="Calibri")
    if subtitle:
        add_textbox(slide, Inches(0.4), Inches(0.95), SW - Inches(0.8), Inches(0.35),
                    subtitle, size=14, color=GRAY)


def add_footer(slide, idx, total):
    add_textbox(slide, SW - Inches(1.5), SH - Inches(0.3), Inches(1.3), Inches(0.25),
                f"{idx} / {total}", size=10, color=GRAY, align=PP_ALIGN.RIGHT)
    add_textbox(slide, Inches(0.3), SH - Inches(0.3), Inches(6), Inches(0.25),
                "CH₄ Emission Modeling over Africa  ·  Mustafa Farhan  ·  2026",
                size=10, color=GRAY)


def add_image_centered(slide, path, top, max_w, max_h):
    """Add image scaled to fit max_w x max_h, horizontally centered."""
    im = Image.open(path)
    iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = int(iw * ratio); h = int(ih * ratio)
    left = int((SW - w) / 2)
    slide.shapes.add_picture(path, left, top, width=w, height=h)


def add_table(slide, rows, left, top, width, height, *,
              header_fill=NAVY, header_color=WHITE, body_size=12, header_size=12):
    n_rows = len(rows); n_cols = len(rows[0])
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
    tbl = tbl_shape.table
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            tf = cell.text_frame
            tf.margin_left = tf.margin_right = Inches(0.08)
            tf.margin_top = tf.margin_bottom = Inches(0.04)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run(); run.text = str(val)
            run.font.name = "Calibri"
            if i == 0:
                cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
                run.font.color.rgb = header_color
                run.font.bold = True
                run.font.size = Pt(header_size)
            else:
                run.font.size = Pt(body_size)
                run.font.color.rgb = DARK
                cell.fill.solid()
                cell.fill.fore_color.rgb = LIGHT if i % 2 == 0 else WHITE
    return tbl


# =====================================================================
# Build slides
# =====================================================================
slides_data = []  # collect (build_fn) so we can paginate footer

def make_title_slide():
    s = prs.slides.add_slide(BLANK)
    # background bar
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    add_textbox(s, Inches(0.5), Inches(1.6), SW - Inches(1.0), Inches(1.8),
                "Machine Learning for CH₄ Emission Estimation over Africa",
                size=40, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(0.5), Inches(3.5), SW - Inches(1.0), Inches(0.6),
                "A Multi-Model Comparison Using TROPOMI Satellite Observations",
                size=20, color=RGBColor(0xCC, 0xDD, 0xFF), align=PP_ALIGN.CENTER)

    add_textbox(s, Inches(0.5), Inches(5.0), SW - Inches(1.0), Inches(0.4),
                "Mustafa Farhan", size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(0.5), Inches(5.4), SW - Inches(1.0), Inches(0.4),
                "Air Quality & Atmospheric Modeling Group  ·  2026",
                size=14, color=RGBColor(0xCC, 0xDD, 0xFF), align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(0.5), Inches(6.4), SW - Inches(1.0), Inches(0.4),
                "CNN  ·  CNN-LSTM  ·  XGBoost  ·  Random Forest  ·  U-Net",
                size=14, color=RGBColor(0x99, 0xBB, 0xFF), align=PP_ALIGN.CENTER)
    return s


def make_outline():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Outline")
    items = [
        "1.  Motivation & Objectives",
        "2.  Study Domain & Datasets",
        "3.  Input Features & CH₄ Anomaly",
        "4.  Methodology — Five ML Models",
        "5.  Hyperparameter Tuning",
        "6.  Training Dynamics",
        "7.  Results — Pixel & National Scale",
        "8.  Feature Importance & Uncertainty",
        "9.  Conclusions & Future Work",
    ]
    tb = s.shapes.add_textbox(Inches(1.5), Inches(1.6), Inches(10), Inches(5))
    tf = tb.text_frame; tf.word_wrap = True
    for i, t in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(10)
        run = p.add_run(); run.text = t
        run.font.size = Pt(20); run.font.name = "Calibri"; run.font.color.rgb = DARK
    return s


def make_motivation():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Motivation")
    add_bullets(s, Inches(0.6), Inches(1.3), Inches(12), Inches(3.5), [
        "CH₄ is the second-largest anthropogenic greenhouse gas (~30 % of post-industrial warming).",
        "Africa is a major and rapidly growing source — wetlands, livestock, oil & gas, waste.",
        "Ground-based monitoring is sparse; bottom-up inventories (EDGAR) lag by years with large uncertainty.",
        "TROPOMI provides daily continent-wide XCH₄ — but converting columns to emissions needs inversion or learning.",
    ], size=17)
    # panel
    panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                               Inches(0.6), Inches(5.0), Inches(12.1), Inches(1.8))
    panel.fill.solid(); panel.fill.fore_color.rgb = LIGHT
    panel.line.color.rgb = BLUE; panel.line.width = Pt(2)
    add_textbox(s, Inches(0.9), Inches(5.15), Inches(11.5), Inches(1.5),
                ["Research Question",
                 "Can data-driven ML models map TROPOMI XCH₄ anomalies (with meteorology and",
                 "population) directly to gridded CH₄ emissions over Africa — and how do different",
                 "architectures (tabular vs. spatial vs. temporal) compare?"],
                size=14, color=DARK)
    # bold the header
    return s


def make_domain():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Study Domain")
    # Left column
    add_textbox(s, Inches(0.6), Inches(1.3), Inches(5.8), Inches(0.4),
                "Spatial", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(0.6), Inches(1.75), Inches(5.8), Inches(2.2), [
        "Continent: Africa",
        "Longitude: −20° to 55°,  Latitude: −40° to 40°",
        "Resolution: 0.1° × 0.1°",
        "Grid: 800 × 750 cells",
    ], size=15)
    add_textbox(s, Inches(0.6), Inches(4.0), Inches(5.8), Inches(0.4),
                "Temporal", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(0.6), Inches(4.45), Inches(5.8), Inches(1.5), [
        "Training: 2019 – 2023  (5 years)",
        "Held-out test: 2024",
        "Annual gridded NetCDF",
    ], size=15)
    # Right column
    add_textbox(s, Inches(6.8), Inches(1.3), Inches(6.0), Inches(0.4),
                "Target Variable", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(6.8), Inches(1.75), Inches(6.0), Inches(2.0), [
        "EDGAR v2025 total CH₄ emissions",
        "Units: tonnes per cell per year",
        "Trained in log₁₀ space; back-transformed for evaluation",
    ], size=15)
    panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                               Inches(6.8), Inches(4.0), Inches(6.0), Inches(1.6))
    panel.fill.solid(); panel.fill.fore_color.rgb = LIGHT
    panel.line.color.rgb = BLUE; panel.line.width = Pt(2)
    add_textbox(s, Inches(7.0), Inches(4.15), Inches(5.6), Inches(1.4),
                ["Filtering & Quality Control",
                 "• Train only on EDGAR > 0 cells",
                 "• Africa shapefile mask applied",
                 "• TROPOMI QA flag = 0 retained only"],
                size=13, color=DARK)
    return s


def make_datasets():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Datasets")
    rows = [
        ["Dataset", "Variable", "Native Res.", "Cadence", "Role"],
        ["TROPOMI WFMD L2", "XCH₄ column", "~0.1°, swath", "Daily", "Primary observation"],
        ["ERA5", "u10, v10, BLH", "0.25°", "Monthly", "Meteorology"],
        ["LandScan", "Population", "~30 arc-sec", "Annual", "Anthropogenic proxy"],
        ["EDGAR v2025", "CH₄ emissions", "0.1°", "Annual", "Ground truth"],
        ["Africa shapefile", "Boundary", "Vector", "Static", "Domain mask"],
    ]
    add_table(s, rows, Inches(0.6), Inches(1.5), Inches(12.1), Inches(3.5),
              body_size=13, header_size=13)
    add_textbox(s, Inches(0.6), Inches(5.6), Inches(12.1), Inches(0.6),
                "All raster inputs harmonized to a common 0.1° grid.",
                size=13, color=GRAY, align=PP_ALIGN.CENTER)
    return s


def make_features():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Input Features (7)")
    add_bullets(s, Inches(0.6), Inches(1.4), Inches(6), Inches(3), [
        "CH₄ Anomaly — XCH₄ minus background",
        "u  —  zonal wind (10 m)",
        "v  —  meridional wind (10 m)",
        "Wind speed  —  √(u² + v²)",
    ], size=17)
    add_bullets(s, Inches(6.8), Inches(1.4), Inches(6), Inches(3), [
        "BLH  —  boundary-layer height",
        "Population  —  LandScan density",
        "Latitude  —  geographic prior",
    ], size=17)
    panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                               Inches(0.6), Inches(4.6), Inches(12.1), Inches(2.2))
    panel.fill.solid(); panel.fill.fore_color.rgb = LIGHT
    panel.line.color.rgb = BLUE; panel.line.width = Pt(2)
    add_textbox(s, Inches(0.9), Inches(4.75), Inches(11.5), Inches(2.0),
                ["Why anomalies?",
                 "Raw XCH₄ is dominated by a large global background (~1.9 ppm) and a strong",
                 "latitudinal gradient. Subtracting a background isolates the local enhancement",
                 "attributable to surface sources."],
                size=14, color=DARK)
    return s


def make_image_slide(title, img, subtitle=None, max_h=Inches(5.6)):
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, title, subtitle=subtitle)
    top = Inches(1.3) if not subtitle else Inches(1.5)
    add_image_centered(s, img, top, SW - Inches(0.8), max_h)
    return s


def make_methodology():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Methodology — Five Models")
    rows = [
        ["Model", "Input Geometry", "Strength"],
        ["XGBoost", "Per-pixel tabular (7 features)", "Fast, interpretable tabular baseline"],
        ["Random Forest", "Per-pixel tabular (7 features)", "Non-parametric, low-tuning"],
        ["CNN", "9 × 9 patches × 7 channels", "Local spatial context"],
        ["CNN-LSTM", "3-year sequence of 9 × 9 patches", "Temporal evolution"],
        ["U-Net", "Full 800 × 750 grid (tiled 128 × 128)", "Global spatial dependencies"],
    ]
    add_table(s, rows, Inches(0.6), Inches(1.4), Inches(12.1), Inches(3.8),
              body_size=14, header_size=14)
    add_textbox(s, Inches(0.6), Inches(5.7), Inches(12.1), Inches(0.5),
                "All models predict log₁₀(emissions + ε) and are back-transformed for evaluation.",
                size=13, color=GRAY, align=PP_ALIGN.CENTER)
    return s


def make_architecture():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "CNN & CNN-LSTM Architectures")
    add_textbox(s, Inches(0.6), Inches(1.3), Inches(12), Inches(0.4),
                "CNN", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(0.6), Inches(1.75), Inches(12.1), Inches(2.2), [
        "Input: 9 × 9 patch × 7 channels",
        "Encoder: 5 Conv-BN-ReLU blocks (7 → 32 → 64 → 96 → 128 → 192) + MaxPool + AdaptiveAvgPool",
        "MLP head: 192 → 1024 → 512 → 1   (depth = 2, dropout = 0.4)",
        "Loss: MSE in log₁₀ space   ·   Optimizer: Adam, lr = 3 × 10⁻³   ·   Batch = 1024",
    ], size=13)
    add_textbox(s, Inches(0.6), Inches(4.4), Inches(12), Inches(0.4),
                "CNN-LSTM", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(0.6), Inches(4.85), Inches(12.1), Inches(2), [
        "Shared CNN encoder (96-d embedding) per year",
        "LSTM: 2 layers, hidden = 512, dropout = 0.3",
        "Window: [t−2, t−1, t]  →  EDGAR(t)",
    ], size=13)
    return s


def make_hyperparams():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Tree-Based Models — Best Hyperparameters")
    # XGB
    add_textbox(s, Inches(0.6), Inches(1.3), Inches(6.0), Inches(0.4),
                "XGBoost", size=18, bold=True, color=NAVY)
    rows_x = [
        ["Parameter", "Value"],
        ["n_estimators", "10,000"],
        ["max_depth", "14"],
        ["learning_rate", "0.01"],
        ["min_child_weight", "2"],
        ["subsample", "1.0"],
        ["colsample_bytree", "0.9"],
        ["reg_alpha / lambda", "1.0 / 2.0"],
        ["tree_method", "hist"],
    ]
    add_table(s, rows_x, Inches(0.6), Inches(1.8), Inches(5.8), Inches(4.8),
              body_size=12, header_size=12)
    # RF
    add_textbox(s, Inches(7.0), Inches(1.3), Inches(6.0), Inches(0.4),
                "Random Forest", size=18, bold=True, color=NAVY)
    rows_r = [
        ["Parameter", "Value"],
        ["n_estimators", "1,000"],
        ["max_depth", "None"],
        ["max_features", "0.75"],
        ["min_samples_leaf", "1"],
        ["min_samples_split", "2"],
    ]
    add_table(s, rows_r, Inches(7.0), Inches(1.8), Inches(5.8), Inches(3.0),
              body_size=12, header_size=12)
    add_textbox(s, Inches(7.0), Inches(5.0), Inches(5.8), Inches(1.5),
                ["Sequential GridSearchCV (2-fold):",
                 "each parameter tuned independently,",
                 "locked, then next stage."],
                size=12, color=GRAY)
    return s


def make_results_table():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Results — Model Ranking (2024 Held-Out Test)")
    rows = [
        ["Rank", "Model", "R² (log₁₀)", "RMSE (log₁₀)", "Pearson r"],
        ["1", "CNN", "0.929", "0.199", "0.882"],
        ["2", "CNN-LSTM", "0.885", "0.253", "0.847"],
        ["3", "Random Forest", "0.832", "0.303", "0.637"],
        ["4", "XGBoost", "0.823", "0.310", "0.452"],
        ["5", "U-Net", "0.813", "0.323", "0.447"],
    ]
    add_table(s, rows, Inches(1.5), Inches(1.5), Inches(10.3), Inches(3.2),
              body_size=14, header_size=14)
    panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                               Inches(0.6), Inches(5.2), Inches(12.1), Inches(1.7))
    panel.fill.solid(); panel.fill.fore_color.rgb = LIGHT
    panel.line.color.rgb = ACCENT; panel.line.width = Pt(2)
    add_textbox(s, Inches(0.9), Inches(5.35), Inches(11.5), Inches(1.5),
                ["Key finding",
                 "CNN wins:  9 × 9 local-patch context + deep MLP head beats both temporal",
                 "(CNN-LSTM) and global (U-Net) variants. Tabular models trail by ≈ 0.10 R²."],
                size=14, color=DARK)
    return s


def make_conclusions():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Conclusions")
    add_bullets(s, Inches(0.6), Inches(1.4), Inches(12.1), Inches(5.5), [
        "End-to-end ML mapping works:  TROPOMI XCH₄ + meteorology + population  →  gridded "
        "CH₄ emissions at 0.1°,  R² = 0.93 on a fully held-out year.",
        "Local spatial context matters:  patch-CNN outperforms both global U-Net and pure tabular models.",
        "Temporal context helps only marginally:  3-year CNN-LSTM underperforms single-year CNN — "
        "annual emissions are largely persistent.",
        "Population is the dominant predictor of anthropogenic emissions; CH₄ anomaly contributes a "
        "non-linear signal.",
        "Models generalize well to an unseen year (2024) with calibrated uncertainty estimates.",
    ], size=15)
    return s


def make_future():
    s = prs.slides.add_slide(BLANK)
    add_title_bar(s, "Limitations & Future Work")
    add_textbox(s, Inches(0.6), Inches(1.3), Inches(6.0), Inches(0.4),
                "Limitations", size=18, bold=True, color=NAVY)
    add_bullets(s, Inches(0.6), Inches(1.8), Inches(6.0), Inches(4.5), [
        "EDGAR is itself an estimate — not measured ground truth.",
        "Annual resolution masks seasonal & event-scale emissions.",
        "TROPOMI gaps over persistent cloud / desert albedo regions.",
        "Limited training years (5) for deep temporal models.",
    ], size=14)
    add_textbox(s, Inches(7.0), Inches(1.3), Inches(6.0), Inches(0.4),
                "Future Directions", size=18, bold=True, color=ACCENT)
    add_bullets(s, Inches(7.0), Inches(1.8), Inches(6.0), Inches(4.5), [
        "Monthly / sub-monthly emission mapping.",
        "Sector attribution (O&G vs. wetland vs. livestock).",
        "Hybrid physics-ML inversion (mass-balance constraint).",
        "Transformer / ViT architectures for global context.",
        "Transfer learning to other continents.",
    ], size=14)
    return s


def make_thank_you():
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    bg.fill.solid(); bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()
    add_textbox(s, Inches(0.5), Inches(2.5), SW - Inches(1.0), Inches(1.2),
                "Thank You", size=60, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(0.5), Inches(4.0), SW - Inches(1.0), Inches(0.6),
                "Questions & Discussion", size=22,
                color=RGBColor(0xCC, 0xDD, 0xFF), align=PP_ALIGN.CENTER)
    add_textbox(s, Inches(0.5), Inches(5.5), SW - Inches(1.0), Inches(0.5),
                "Best model:  CNN   ·   Test R² (log₁₀) = 0.929",
                size=16, color=RGBColor(0x99, 0xBB, 0xFF), align=PP_ALIGN.CENTER)
    return s


# Build deck in order
make_title_slide()
make_outline()
make_motivation()
make_domain()
make_datasets()
make_features()
make_image_slide("Three CH₄ Anomaly Methods",
                 f"{PLOTS}/figure_anomaly_comparison.png",
                 subtitle="Domain · Latitude-band · Spatial — default: domain anomaly (best validation R²)")
make_image_slide("Feature Correlations",
                 f"{PLOTS}/figure_correlation_matrix_comparison.png",
                 subtitle="Pearson vs. Spearman; all vs. emission-only pixels")
make_methodology()
make_architecture()
make_hyperparams()
make_image_slide("Hyperparameter Tuning — CNN",
                 f"{PLOTS}/figure_1_cnn_tuning.png",
                 subtitle="Sequential tuning: learning rate, MLP hidden, depth, dropout, weight decay")
make_image_slide("Hyperparameter Tuning — CNN-LSTM",
                 f"{PLOTS}/figure_2_cnn_lstm_tuning.png")
make_image_slide("Hyperparameter Tuning — XGBoost",
                 f"{PLOTS}/figure_3_xgb_tuning.png",
                 subtitle="Nine sequential stages — trees, depth, regularization, sampling, learning rate")
make_image_slide("Hyperparameter Tuning — Random Forest",
                 f"{PLOTS}/figure_4_rf_tuning.png")
make_image_slide("Training Dynamics — CNN",
                 f"{PLOTS}/figure_5_cnn_history.png",
                 subtitle="Loss and validation R² converge smoothly; early stopping on val-loss plateau")
make_image_slide("Training Dynamics — CNN-LSTM",
                 f"{PLOTS}/figure_6_cnn_lstm_history.png")
make_image_slide("Pixel-Level Performance — All Four Models",
                 f"{PLOTS}/figure_7_scatter_performance.png",
                 subtitle="Predicted vs. actual emissions (log₁₀) on train and test sets")
make_results_table()
make_image_slide("Spatial Predictions — 2024",
                 f"{PLOTS}/figure_8_maps.png", max_h=Inches(5.7))
make_image_slide("Pixel & National-Scale Validation",
                 f"{PLOTS}/figure_9_pixel_national_scatter.png",
                 subtitle="Country-aggregated predictions vs. EDGAR national totals",
                 max_h=Inches(5.6))
make_image_slide("Feature Importance",
                 f"{PLOTS}/figure_feature_importance.png",
                 subtitle="Population dominates; CH₄ anomaly, latitude, BLH are consistent secondary contributors")
make_image_slide("Prediction Uncertainty",
                 f"{PLOTS}/figure_uncertainty_maps.png",
                 subtitle="Quantile (XGB/RF) and MC-dropout (CNN/CNN-LSTM) intervals")
make_conclusions()
make_future()
make_thank_you()

# Add page numbers & footer (skip title and thank-you)
total = len(prs.slides)
for i, slide in enumerate(prs.slides, start=1):
    if i == 1 or i == total:
        continue
    add_footer(slide, i, total)

prs.save(OUT)
print(f"Saved → {OUT}")
print(f"Total slides: {total}")
