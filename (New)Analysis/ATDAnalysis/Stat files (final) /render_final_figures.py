"""render_final_figures.py
=========================
최종 논문 피규어 3개를 통일된 스타일로 생성하는 스크립트.

  Fig A: On-touch vs In-air
  Fig B: Fingerpad vs Periungual On-touch (0.4 g extended)
  Fig C: On-nail (C+D) vs Off-nail (A+F) pooled

► 스타일을 바꾸려면 UNIFIED_STYLE 딕셔너리(Section 2)만 수정하세요.
► 실행 방법:
      python "(New)Analysis/ATDAnalysis/render_final_figures.py"

출력 파일 (2-col, 600 dpi):
  atd_c1_outputs/Fig2_ontouch_vs_inair(final)_2col.png
  atd_c1_outputs/Fig3_future_0p4g(final)_2col.png
  figures/onnail_vs_offnail_pooled(final).png
"""

import os
import glob
import importlib.util

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.family"]     = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
import matplotlib.patches as mpatches
from matplotlib.ticker import FixedLocator
from matplotlib.transforms import blended_transform_factory
import seaborn as sns
import statsmodels.formula.api as smf

# =============================================================================
# 1. PATHS
# =============================================================================
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
ATD_ROOT    = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
ATD_C1_PATH = os.path.join(SCRIPT_DIR, "(Final)ATD_C1_Fig(Anika).py")
OUT_C1      = os.path.join(ATD_ROOT, "atd_c1_outputs")
OUT_AGG     = os.path.join(ATD_ROOT, "figures")
OUT_FINAL   = os.path.join(ATD_ROOT, "Final")
OUT_FINAL2  = os.path.join(ATD_ROOT, "Final2")
OUT_FINAL2_NAMED = os.path.join(ATD_ROOT, "Final2(n=all in one)")
OUT_FINAL3  = os.path.join(ATD_ROOT, "Final3")
OUT_FINAL3_NAMED = os.path.join(ATD_ROOT, "Final3(n=30 half|half)")
OUT_FINAL4  = os.path.join(ATD_ROOT, "Final4")
PAD_BOX_SOURCE = "Volar finger pad (this study)"
os.makedirs(OUT_C1, exist_ok=True)
os.makedirs(OUT_AGG, exist_ok=True)
os.makedirs(OUT_FINAL, exist_ok=True)
os.makedirs(OUT_FINAL3, exist_ok=True)
os.makedirs(OUT_FINAL4, exist_ok=True)

# Shared On-touch blue — all box plots in Final/ use this base color
ON_TOUCH_BLUE = "#10559A"

# =============================================================================
# 2. UNIFIED STYLE  ← 이 딕셔너리 하나만 수정하면 세 피규어 모두 반영됩니다
# =============================================================================
UNIFIED_STYLE = dict(
    # ── Colors ───────────────────────────────────────────────────────────────
    IN_AIR                    = "#6A4A3C",   # In-air (brown)
    ON_TOUCH                  = ON_TOUCH_BLUE,   # On-touch (blue)
    POOL_ON_NAIL              = ON_TOUCH_BLUE,   # pooled On-nail — same as On-touch
    POOL_OFF_NAIL             = ON_TOUCH_BLUE,   # pooled Off-nail — same as On-touch
    ACCENT_RED                = "#BF2C23",   # median line
    BLACK                     = "#1A1A1A",
    KAO_COLOR                 = "#5A5A5A",   # Fingerpad (gray)


    # ── Scatter ──────────────────────────────────────────────────────────────
    STRIP_ALPHA               = 0.50,
    SCATTER_HSB_BRIGHTNESS    = 0.60,
    SCATTER_TRIANGLE_HSB_BRIGHTNESS = 0.45,  # slightly darker ▲ (partial n=15)

    # ── Box fill ─────────────────────────────────────────────────────────────
    COND_BOX_BRIGHTNESS       = 0.88,
    COND_BOX_SATURATION_SCALE = 0.40,
    COND_BOX_ALPHA_HEX        = "40",       # ~25% opacity

    # ── Line widths ──────────────────────────────────────────────────────────
    BOX_LINEWIDTH             = 0.8,
    CAP_LINEWIDTH             = 0.5,
    BRACKET_LINEWIDTH         = 1.5,

    # ── Font sizes ───────────────────────────────────────────────────────────
    FONT_TICK                 = 16,
    FONT_LABEL                = 17,
    FONT_LEGEND               = 12,
    FONT_ANNOT                = 10,
    FONT_BRACKET_STAR         = 15,  # significance asterisk size (*** / *)
    FONT_PANEL_TITLE          = 14,  # force panel titles (0.16 g, 0.4 g, …)

    # ── Y-axis  (세 피규어 모두 동일한 tick 간격) ─────────────────────────────
    ACCURACY_YTICKS           = (0, 20, 40, 60, 80, 100),

    # ── Tick lengths (x/y equal — fraction of respective axis dimension) ─────
    TICK_LEN_AXES             = 0.016,
)

# 2-col export (unified canvas: 2102×1298 px)
EXPORT_WIDTH = 2102
EXPORT_HEIGHT = 1298
EXPORT_TAG   = "2col"
POOLED_FIGSIZE = (8.0, round(8.0 * EXPORT_HEIGHT / EXPORT_WIDTH, 3))

# =============================================================================
# 3. Load & patch atd_c1 module
#    (데이터 로딩·전처리도 여기서 수행됨 → atd_c1.df_raw 사용 가능)
# =============================================================================
print("Loading atd_c1 module …")
_spec  = importlib.util.spec_from_file_location("atd_c1", ATD_C1_PATH)
atd_c1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(atd_c1)

# Patch all overridable style constants
for _k, _v in UNIFIED_STYLE.items():
    if hasattr(atd_c1, _k):
        setattr(atd_c1, _k, _v)

# Re-sync derived aliases
atd_c1.CRITERION_COLOR             = atd_c1.BLACK
atd_c1.ON_TOUCH_BOX_BRIGHTNESS     = UNIFIED_STYLE["COND_BOX_BRIGHTNESS"]
atd_c1.ON_TOUCH_BOX_SATURATION_SCALE = UNIFIED_STYLE["COND_BOX_SATURATION_SCALE"]
atd_c1.ON_TOUCH_BOX_ALPHA_HEX      = UNIFIED_STYLE["COND_BOX_ALPHA_HEX"]
atd_c1.OUT_DIR = OUT_C1

# Convenience shortcuts
S             = UNIFIED_STYLE
pale_box_face = atd_c1.pale_box_face

FONT_TICK     = S["FONT_TICK"]
FONT_LABEL    = S["FONT_LABEL"]
BLACK         = S["BLACK"]
ACCENT_RED    = S["ACCENT_RED"]
BOX_LINEWIDTH = S["BOX_LINEWIDTH"]
CAP_LINEWIDTH = S["CAP_LINEWIDTH"]
ON_TOUCH      = S["ON_TOUCH"]

POOLED_Y_TICKS    = list(S["ACCURACY_YTICKS"])
POOLED_YLIM_TOP   = 120
POOLED_Y_AXIS_TOP = 100


# =============================================================================
# 4. Helper: save at 2-col width
# =============================================================================
def save_final(fig, out_path, width_px=EXPORT_WIDTH, height_px=EXPORT_HEIGHT):
    import io
    from PIL import Image

    buf = io.BytesIO()
    fig.savefig(
        buf, format="png", dpi=600, bbox_inches="tight",
        pad_inches=0.04, facecolor="white",
    )
    buf.seek(0)
    master = Image.open(buf).convert("RGB")
    master.resize((width_px, height_px), Image.Resampling.LANCZOS).save(out_path)
    print(f"  Saved → {out_path}  ({width_px}×{height_px} px)")


def publish_to_final(src_path, dest_name, dest_dir=None):
    """Copy a rendered PNG into ATDAnalysis/Final/ (or dest_dir)."""
    import shutil

    dest = os.path.join(dest_dir if dest_dir is not None else OUT_FINAL, dest_name)
    shutil.copy2(src_path, dest)
    print(f"  Published → {dest}")


FULL_COHORT_FORCES = (0.07, 1.0, 1.4)
PARTIAL_COHORT_FORCES = (0.16, 0.4, 0.6)


def _force_isin(series, values):
    arr = series.to_numpy(dtype=float)
    mask = np.zeros(len(series), dtype=bool)
    for v in values:
        mask |= np.isclose(arr, v)
    return mask


def _cohort_split(df):
    """P1–P46: 0.07/1.0/1.4 g. P61–P75 + P91–P105: 0.16/0.4/0.6 g."""
    sub_col = atd_c1.SUBJECT_COL
    is_partial = df[sub_col].isin(atd_c1._PARTIAL_SUBJ)
    keep = (
        (~is_partial & _force_isin(df["Force_Val"], FULL_COHORT_FORCES))
        | (is_partial & _force_isin(df["Force_Val"], PARTIAL_COHORT_FORCES))
    )
    return df[keep].copy()


def _mode_tag(full=False, split=False):
    if split:
        return "split"
    if full:
        return "full"
    return "final"


def _curdata(full=False, split=False):
    if split:
        return _cohort_split(atd_c1.df_raw_full.copy())
    return (atd_c1.df_raw_full if full else atd_c1.df_raw).copy()


def _print_cohort_n(df, title=""):
    sub_col = atd_c1.SUBJECT_COL
    partial = atd_c1._PARTIAL_SUBJ
    p04 = atd_c1._P04_ONLY_SUBJ
    p61 = partial - p04
    if title:
        print(title)
    rows = []
    for fval in sorted(df["Force_Val"].unique()):
        subf = df[np.isclose(df["Force_Val"], fval)]
        n_full = subf.loc[~subf[sub_col].isin(partial), sub_col].nunique()
        n_p61 = subf.loc[subf[sub_col].isin(p61), sub_col].nunique()
        n_p91 = subf.loc[subf[sub_col].isin(p04), sub_col].nunique()
        total = n_full + n_p61 + n_p91
        print(
            f"  {fval:g} g: P1–P46 n={n_full}, P61–P75 n={n_p61}, "
            f"P91–P105 n={n_p91}, total n={total}"
        )
        rows.append({
            "force_g": float(fval), "P1-P46": n_full, "P61-P75": n_p61,
            "P91-P105": n_p91, "total": total,
        })
    return rows


def _ontouch_peri_label(df_peri, full=False):
    sub_col = atd_c1.SUBJECT_COL
    n_full = df_peri.loc[~df_peri[sub_col].isin(atd_c1._PARTIAL_SUBJ), sub_col].nunique()
    n_p61 = df_peri.loc[
        df_peri[sub_col].isin(atd_c1._PARTIAL_SUBJ - atd_c1._P04_ONLY_SUBJ), sub_col
    ].nunique()
    n_p91 = df_peri.loc[df_peri[sub_col].isin(atd_c1._P04_ONLY_SUBJ), sub_col].nunique()
    if full:
        return (
            f"Dorsal nail fold: On-touch\n"
            f"(this study, \u25cf n={n_full}, $\\blacktriangle$ n={n_p61}+{n_p91})"
        )
    return atd_c1.ONTouch_LABEL


# =============================================================================
# 5. Fig A — On-touch vs In-air
# =============================================================================
def _partial_04_only(df):
    """Keep P61–P75 and P91–P105 periungual rows at 0.4 g only."""
    sub_col = atd_c1.SUBJECT_COL
    is_partial = df[sub_col].isin(atd_c1._PARTIAL_SUBJ)
    return df[~is_partial | np.isclose(df["Force_Val"], 0.4)].copy()


def generate_fig2(full=False, split=False):
    tag = _mode_tag(full, split)
    print(f"\n[Fig A] On-touch vs In-air ({tag}) …")
    df_raw = _curdata(full, split)
    if not full and not split:
        df_raw = _partial_04_only(df_raw)
    _print_cohort_n(df_raw)
    cond_list = [c for c in ["In-air", "On-touch (Mid)"]
                 if c in df_raw["Condition"].unique()]
    cond_colors = {
        "In-air":         S["IN_AIR"],
        "On-touch (Mid)": S["ON_TOUCH"],
    }
    atd_c1.plot_ontouch_vs_inair(
        df_raw,
        cond_list,
        cond_colors,
        f"Fig2_ontouch_vs_inair({tag})",
        export_widths=((EXPORT_TAG, EXPORT_WIDTH),),
        scatter_brightness=S["SCATTER_HSB_BRIGHTNESS"],
        partial_subjects=atd_c1._PARTIAL_SUBJ,
    )


# =============================================================================
# 6. Fig B — Fingerpad vs Periungual On-touch (0.4 g extended)
# =============================================================================
def generate_fig3(full=False, split=False):
    tag = _mode_tag(full, split)
    print(f"\n[Fig B] Fingerpad vs Periungual On-touch (0.4 g extended, {tag}) …")
    # Kao data extended to 0.4 g (same as export_fig3_future_0p4g in atd_c1)
    kao_rows_ext = []
    for force, vals in atd_c1.KAO_PAINT_RAW.items():
        if force <= 0.4:
            for pid, v in enumerate(vals):
                kao_rows_ext.append({
                    "Force_Val":   float(force),
                    "Score":       float(v),
                    "Source":      atd_c1.KAO_LABEL,
                    "Participant": f"KP{pid + 1}",
                })
    df_kao_ext = pd.DataFrame(kao_rows_ext)
    df_peri = _curdata(full, split)
    df_peri = df_peri[df_peri["Condition"] == "On-touch (Mid)"].copy()
    if not full and not split:
        df_peri = _partial_04_only(df_peri)
    _print_cohort_n(df_peri)

    pale_kw = dict(
        peri_box_brightness       = S["COND_BOX_BRIGHTNESS"],
        peri_box_alpha_hex        = S["COND_BOX_ALPHA_HEX"],
        peri_box_saturation_scale = S["COND_BOX_SATURATION_SCALE"],
    )
    atd_c1.plot_kao_vs_periungual(
        df_peri,
        _ontouch_peri_label(df_peri, full=full or split),
        S["ON_TOUCH"],
        f"Fig3_future_0p4g({tag})",
        export_widths=((EXPORT_TAG, EXPORT_WIDTH),),
        region_background=False,
        region_labels=False,
        highlight_forces=[0.07, 0.4],
        scatter_brightness=S["SCATTER_HSB_BRIGHTNESS"],
        kao_df_override=df_kao_ext,
        partial_subjects=atd_c1._PARTIAL_SUBJ,
        participant_median=True,
        **pale_kw,
    )


# =============================================================================
# 6b. Fig B (full Kao) — Fingerpad (all forces) vs Periungual On-touch
# =============================================================================
def generate_fig3_full_kao(full=False, split=False):
    tag = _mode_tag(full, split)
    print(f"\n[Fig B full-Kao] Fingerpad (0.02–1.4 g) vs Periungual On-touch ({tag}) …")
    # All Kao forces included (0.02, 0.04, 0.07, 0.40, 1.00, 1.40 g)
    kao_rows_all = []
    for force, vals in atd_c1.KAO_PAINT_RAW.items():
        for pid, v in enumerate(vals):
            kao_rows_all.append({
                "Force_Val":   float(force),
                "Score":       float(v),
                "Source":      atd_c1.KAO_LABEL,
                "Participant": f"KP{pid + 1}",
            })
    df_kao_all = pd.DataFrame(kao_rows_all)
    df_peri = _curdata(full, split)
    df_peri = df_peri[df_peri["Condition"] == "On-touch (Mid)"].copy()
    if not full and not split:
        df_peri = _partial_04_only(df_peri)
    _print_cohort_n(df_peri)

    pale_kw = dict(
        peri_box_brightness       = S["COND_BOX_BRIGHTNESS"],
        peri_box_alpha_hex        = S["COND_BOX_ALPHA_HEX"],
        peri_box_saturation_scale = S["COND_BOX_SATURATION_SCALE"],
    )
    atd_c1.plot_kao_vs_periungual(
        df_peri,
        _ontouch_peri_label(df_peri, full=full or split),
        S["ON_TOUCH"],
        f"Fig3_future_full_kao({tag})",
        export_widths=((EXPORT_TAG, EXPORT_WIDTH),),
        region_background=False,
        region_labels=False,
        highlight_forces=[0.07, 0.4, 1.0, 1.4],
        highlight_force_edge_pad={
            1.0: (0.06, 0.01),
            1.4: (0.01, 0.04),
        },
        highlight_force_min_gap=0.05,
        scatter_brightness=S["SCATTER_HSB_BRIGHTNESS"],
        kao_df_override=df_kao_all,
        partial_subjects=atd_c1._PARTIAL_SUBJ,
        participant_median=True,
        **pale_kw,
    )


# =============================================================================
# 6c. Fig3ver2 — full Kao + this-study fingerpad (PadData) as squares
# =============================================================================
def _fig3ver_fingerpad_frames():
    """Kao n=5 + PadData subject medians for Fig3ver2/ver3 boxes."""
    if atd_c1.df_pad.empty:
        raise FileNotFoundError(
            f"No PadData CSVs found:\n  {atd_c1.PAD_FILE_PATTERN}"
        )
    n_pad = atd_c1.n_pad_subjects
    sub_col = atd_c1.SUBJECT_COL
    pad_trial = atd_c1.df_pad.copy()
    pad_med = (
        pad_trial
        .groupby([sub_col, "Force_Val"], as_index=False)["Score"]
        .median()
    )
    kao_rows_all = []
    for force, vals in atd_c1.KAO_PAINT_RAW.items():
        for pid, v in enumerate(vals):
            kao_rows_all.append({
                "Force_Val":   float(force),
                "Score":       float(v),
                "Source":      atd_c1.KAO_LABEL,
                "Participant": f"KP{pid + 1}",
                "Dataset":     "Kao et al. 2022",
            })
    df_kao_all = pd.DataFrame(kao_rows_all)
    pad_for_box = pad_med.rename(columns={sub_col: "Participant"}).copy()
    pad_for_box["Source"] = PAD_BOX_SOURCE
    pad_for_box["Dataset"] = "this study"
    df_finger = pd.concat(
        [
            df_kao_all[["Force_Val", "Score", "Source", "Participant", "Dataset"]],
            pad_for_box[["Force_Val", "Score", "Source", "Participant", "Dataset"]],
        ],
        ignore_index=True,
    )
    return n_pad, sub_col, pad_trial, pad_med, pad_for_box, df_finger


def _plot_fig3ver(df_peri, save_stem, peri_label, n_pad, df_finger, square_ids,
                  highlight_forces=None, force_x_gaps=None):
    pale_kw = dict(
        peri_box_brightness       = S["COND_BOX_BRIGHTNESS"],
        peri_box_alpha_hex        = S["COND_BOX_ALPHA_HEX"],
        peri_box_saturation_scale = S["COND_BOX_SATURATION_SCALE"],
    )
    force_gap = 1.5
    fig3_w, fig3_h = EXPORT_WIDTH, EXPORT_HEIGHT
    ver2_h = 2013
    ver2_w = round(fig3_w * ver2_h / fig3_h * force_gap)
    figsize_h = 6.8
    figsize_w = 8.0 * ver2_w / fig3_w
    if "Dataset" in df_finger.columns:
        star_ids = set(
            df_finger.loc[df_finger["Dataset"] == "Kao et al. 2022", "Participant"]
        )
    else:
        star_ids = {p for p in df_finger["Participant"] if str(p).startswith("KP")}
    sub_col = atd_c1.SUBJECT_COL
    n_circ = df_peri.loc[~df_peri[sub_col].isin(atd_c1._PARTIAL_SUBJ), sub_col].nunique()
    n_tri = df_peri.loc[df_peri[sub_col].isin(atd_c1._PARTIAL_SUBJ), sub_col].nunique()
    peri_box_label = "Dorsal nail fold: On-touch\n(this study)"
    atd_c1.plot_kao_vs_periungual(
        df_peri,
        peri_box_label,
        S["ON_TOUCH"],
        save_stem,
        export_widths=((EXPORT_TAG, ver2_w, ver2_h),),
        region_background=False,
        region_labels=False,
        highlight_forces=(
            "all" if highlight_forces is None else highlight_forces
        ),
        highlight_force_color="#B0B0B0",
        highlight_force_alpha=0.07,
        highlight_force_edge_pad=0.08,
        highlight_force_min_gap=0.10,
        scatter_brightness=S["SCATTER_HSB_BRIGHTNESS"],
        kao_df_override=df_finger,
        partial_subjects=atd_c1._PARTIAL_SUBJ,
        participant_median=True,
        square_subjects=square_ids,
        square_label=f"This study (pad), n={n_pad}",
        star_subjects=star_ids,
        star_label="Kao et al. 2022, n=5",
        peri_circle_label=f"P1–P46, n={n_circ}",
        peri_triangle_label=f"P61–P75 + P91–P105, n={n_tri}",
        kao_legend_label="Kao et al. 2022, n=5",
        figsize=(figsize_w, figsize_h),
        preserve_aspect=False,
        force_x_gaps=force_x_gaps,
        default_force_gap=force_gap,
        **pale_kw,
    )


def generate_fig3ver2(full=False, split=False):
    tag = _mode_tag(full, split)
    print(f"\n[Fig3ver2] Kao fingerpad + this-study PadData ({tag}) …")
    n_pad, sub_col, pad_trial, pad_med, pad_for_box, df_finger = _fig3ver_fingerpad_frames()
    if not full and not split:
        print("\nPad subject medians (%):")
        print(pad_med.pivot(index=sub_col, columns="Force_Val", values="Score")
              .round(1).to_string())
        box_stats = (
            df_finger.groupby("Force_Val")["Score"]
            .agg(n="count", median="median", q1=lambda s: s.quantile(0.25),
                 q3=lambda s: s.quantile(0.75), mean="mean")
            .round(2)
            .reset_index()
        )
        print(f"\nCombined fingerpad box stats (Kao n=5 + pad n={n_pad}):")
        print(box_stats.to_string(index=False))
        trial_csv = os.path.join(OUT_C1, "Fig3ver2_pad_trial_scores.csv")
        med_csv   = os.path.join(OUT_C1, "Fig3ver2_pad_subject_medians.csv")
        pts_csv   = os.path.join(OUT_C1, "Fig3ver2_fingerpad_combined_points.csv")
        box_csv   = os.path.join(OUT_C1, "Fig3ver2_fingerpad_box_stats.csv")
        pad_trial[[sub_col, "Force", "Force_Val", "Target", "Response", "Score"]].to_csv(
            trial_csv, index=False
        )
        pad_med.to_csv(med_csv, index=False)
        df_finger.to_csv(pts_csv, index=False)
        box_stats.to_csv(box_csv, index=False)

    df_peri = _curdata(full, split)
    df_peri = df_peri[df_peri["Condition"] == "On-touch (Mid)"].copy()
    if not full and not split:
        df_peri = _partial_04_only(df_peri)
    _print_cohort_n(df_peri, "  periungual")
    square_ids = set(pad_for_box["Participant"].unique())
    stem = f"Fig3ver2_{tag}" if tag != "final" else "Fig3ver2"
    _plot_fig3ver(df_peri, stem, _ontouch_peri_label(df_peri, full=full or split),
                  n_pad, df_finger, square_ids)


def generate_fig3ver3(full=False, split=False):
    """Fig3ver2 layout; Final = P61+ periungual 0.4 g only; Final2 = all CurData;
    Final3 = P1–P46 at 0.07/1.0/1.4, P61+ at 0.16/0.4/0.6."""
    tag = _mode_tag(full, split)
    print(f"\n[Fig3ver3] {tag} …")
    n_pad, sub_col, _pad_trial, _pad_med, pad_for_box, df_finger = _fig3ver_fingerpad_frames()
    df_peri = _curdata(full, split)
    df_peri = df_peri[df_peri["Condition"] == "On-touch (Mid)"].copy()
    if not full and not split:
        df_peri = _partial_04_only(df_peri)
    _print_cohort_n(df_peri, "  periungual")
    square_ids = set(pad_for_box["Participant"].unique())
    stem = f"Fig3ver3_{tag}" if tag != "final" else "Fig3ver3"
    _plot_fig3ver(
        df_peri, stem, _ontouch_peri_label(df_peri, full=full or split),
        n_pad, df_finger, square_ids,
    )


# =============================================================================
# 7. Fig C — On-nail (C+D) vs Off-nail (A+F) pooled
#    (atd_c1.df_raw 재사용 — 별도 데이터 로딩 불필요)
# =============================================================================

def _subject_area_pool_v(df_in, sub_col, score_col, area_group_map, force_val):
    """Per-subject mean accuracy per area, relabelled to group (generic score column)."""
    areas = list(area_group_map.keys())
    sub   = df_in[df_in["Area"].isin(areas)].dropna(
        subset=[sub_col, "Area", score_col]
    )
    sub   = sub[np.isclose(sub["Force_Val"], force_val)]
    if sub.empty:
        return pd.DataFrame(columns=[sub_col, "Area", "Group", "accuracy"])
    agg = (
        sub.groupby([sub_col, "Area"], as_index=False)[score_col]
        .mean()
        .rename(columns={score_col: "accuracy"})
    )
    agg["Group"] = agg["Area"].map(area_group_map)
    return agg


def _lme_two_groups(df, sub_col, ref_group, target_group):
    sub = df[df["Group"].isin([ref_group, target_group])].dropna(
        subset=[sub_col, "Group", "accuracy"]
    )
    if sub[sub_col].nunique() < 2 or sub["Group"].nunique() < 2:
        return None
    formula = f"accuracy ~ C(Group, Treatment(reference='{ref_group}'))"
    try:
        res = smf.mixedlm(formula, sub, groups=sub[sub_col]).fit(reml=True)
        col = f"C(Group, Treatment(reference='{ref_group}'))[T.{target_group}]"
        if col not in res.params.index:
            return None
        ci = res.conf_int().loc[col]
        return {
            "coef":  float(res.params[col]),
            "ci_lo": float(ci[0]),
            "ci_hi": float(ci[1]),
            "p":     float(res.pvalues[col]),
        }
    except Exception:
        return None


def _sig_bracket(ax, x_l, x_r, y_base, text="", tick_h=0.5, text_pad=0.0):
    mid   = (x_l + x_r) / 2
    y_top = y_base + tick_h
    ax.plot([x_l, x_r], [y_top, y_top],
            color=ACCENT_RED, linewidth=S["BRACKET_LINEWIDTH"], clip_on=False, zorder=25)
    ax.text(mid, y_top + text_pad, text,
            ha="center", va="bottom", fontsize=S["FONT_BRACKET_STAR"],
            color=ACCENT_RED, fontweight="bold", clip_on=False, zorder=26)


def _force_title(ax, force_val, y=0.95):
    txt = f"{force_val:g}"
    if "." not in txt:
        txt += ".0"
    ax.text(0.5, y, f"{txt} g", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=S["FONT_PANEL_TITLE"],
            fontweight="normal", clip_on=False)


def _scatter_strip(ax, x_pos, vals, subjects, partial_set, color, jitter_arr):
    rgba = atd_c1._hsb_scatter_rgba(
        color,
        brightness=S["SCATTER_HSB_BRIGHTNESS"],
        alpha=S["STRIP_ALPHA"],
    )
    rgba_tri = atd_c1._hsb_scatter_rgba(
        color,
        brightness=S.get(
            "SCATTER_TRIANGLE_HSB_BRIGHTNESS",
            atd_c1.SCATTER_TRIANGLE_HSB_BRIGHTNESS,
        ),
        alpha=S["STRIP_ALPHA"],
    )
    mask = np.array([s in partial_set for s in subjects])
    kw   = dict(linewidths=0, zorder=3, clip_on=False)
    if (~mask).any():
        ax.scatter(x_pos + jitter_arr[~mask], vals[~mask],
                   c=[rgba] * int((~mask).sum()), s=3.5 ** 2, marker="o", **kw)
    if mask.any():
        ax.scatter(x_pos + jitter_arr[mask], vals[mask],
                   c=[rgba_tri] * int(mask.sum()), s=(3.5 * 1.3) ** 2, marker="^", **kw)


def _inward_ticks(ax, x_positions, y_ticks):
    frac_x = S["TICK_LEN_AXES"]
    frac_y = atd_c1.y_tick_frac_match_x(ax, frac_x)
    ax.tick_params(axis="both", which="both", length=0)
    x_tr = blended_transform_factory(ax.transData, ax.transAxes)
    y_tr = blended_transform_factory(ax.transAxes, ax.transData)
    kw   = dict(color=BLACK, linewidth=1.0, solid_capstyle="butt",
                clip_on=False, zorder=6)
    for xi in x_positions:
        ax.plot([xi, xi], [0, frac_x], transform=x_tr, **kw)
    lo, hi = ax.get_ylim()
    for y in y_ticks:
        if lo - 1e-9 <= y <= hi + 1e-9:
            ax.plot([0, frac_y], [y, y], transform=y_tr, **kw)


def generate_pooled(full=False, split=False):
    tag = _mode_tag(full, split)
    print(f"\n[Fig C] On-nail (C+D) vs Off-nail (A+F) pooled ({tag}) …")

    df = _curdata(full, split)
    sub_col    = atd_c1.SUBJECT_COL
    p04_only = getattr(atd_c1, "_P04_ONLY_SUBJ", set())
    partial_s  = atd_c1._PARTIAL_SUBJ
    if not full and not split:
        df = _partial_04_only(df)
    df["Relative_Score"] = df["Score"]
    EXCLUDE    = {0.07, 1.4}
    plot_forces = sorted(f for f in df["Force_Val"].unique() if f not in EXCLUDE)
    _print_cohort_n(df[df["Force_Val"].isin(plot_forces)])

    POOL_GROUP_MAP   = {"C": "On-nail", "D": "On-nail",
                        "A": "Off-nail", "F": "Off-nail"}
    POOL_GROUP_ORDER = ["Off-nail", "On-nail"]
    POOL_PALETTE     = {"On-nail": S["POOL_ON_NAIL"], "Off-nail": S["POOL_OFF_NAIL"]}
    POOL_X_LABELS    = ["Lateral\n(a+f)", "Proximal\n(c+d)"]
    FONT_XTICK       = 12

    fig, axes = plt.subplots(1, len(plot_forces),
                             figsize=POOLED_FIGSIZE, facecolor="white")
    if len(plot_forces) == 1:
        axes = [axes]

    rng = np.random.default_rng(42)

    for ax, fval in zip(axes, plot_forces):
        df_f = _subject_area_pool_v(df, sub_col, "Relative_Score",
                                    POOL_GROUP_MAP, fval)
        lme  = _lme_two_groups(df_f, sub_col,
                               ref_group="Off-nail", target_group="On-nail")

        tops = {}
        for xi, grp in enumerate(POOL_GROUP_ORDER):
            rows  = df_f[df_f["Group"] == grp].dropna(subset=["accuracy"])
            data  = rows["accuracy"].values
            subjs = rows[sub_col].values
            bp = ax.boxplot(
                [data], positions=[xi], widths=0.45,
                patch_artist=True, showfliers=False, zorder=2,
                whiskerprops=dict(color=BLACK, linewidth=BOX_LINEWIDTH),
                capprops    =dict(color=BLACK, linewidth=CAP_LINEWIDTH),
                medianprops =dict(color=ACCENT_RED, linewidth=2.0),
                boxprops    =dict(facecolor=pale_box_face(POOL_PALETTE[grp]),
                                  edgecolor=BLACK, linewidth=BOX_LINEWIDTH),
            )
            whiskers = [w.get_ydata()[1] for w in bp["whiskers"]]
            tops[grp] = max(whiskers) if whiskers else 0.0
            jitter    = rng.uniform(-0.12, 0.12, size=len(data))
            _scatter_strip(ax, xi, data, subjs, partial_s,
                           POOL_PALETTE[grp], jitter)

        if lme:
            star  = ("***" if lme["p"] < 0.001 else
                     "**"  if lme["p"] < 0.01  else
                     "*"   if lme["p"] < 0.05  else "n.s.")
            y_brk = max(max(tops.values()) + 3.0, 103)
            _sig_bracket(ax, 0, 1, y_brk, text=star)

        ax.axhline(80, color=BLACK, linestyle="--",
                   linewidth=1.0, alpha=0.85, zorder=20)
        _force_title(ax, fval)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(POOL_X_LABELS, fontsize=FONT_XTICK)
        ax.set_yticks(POOLED_Y_TICKS)
        ax.yaxis.set_major_locator(FixedLocator(POOLED_Y_TICKS))
        ax.tick_params(axis="y", labelsize=FONT_TICK)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(-5, POOLED_YLIM_TOP)
        ax.spines["left"].set_bounds(-5, POOLED_Y_AXIS_TOP)
        sns.despine(ax=ax)
        if fval == plot_forces[0]:
            ax.set_ylabel("Detection Accuracy (%)", fontsize=FONT_LABEL)
        else:
            ax.set_ylabel("")
            ax.tick_params(axis="y", labelleft=False)

    fig.subplots_adjust(left=0.08, right=0.97, top=0.96, bottom=0.12, wspace=0.18)
    fig.canvas.draw()
    for ax in axes:
        _inward_ticks(ax, x_positions=[0, 1], y_ticks=POOLED_Y_TICKS)

    out = os.path.join(OUT_AGG, f"onnail_vs_offnail_pooled({tag}).png")
    save_final(fig, out)
    plt.close(fig)
    return out


def publish_final_figures():
    """Sync the three publication figures into ATDAnalysis/Final/."""
    print("\n[Publishing] Copy figures to Final/ …")
    publish_to_final(
        os.path.join(OUT_C1, "Fig2_ontouch_vs_inair(final)_2col.png"),
        "Fig2_ontouch_vs_inair_2col.png",
    )
    publish_to_final(
        os.path.join(OUT_C1, "Fig2_ontouch_vs_inair(final)_2col.png"),
        "Fig2_ontouch_vs_inair_2col(final).png",
    )
    publish_to_final(
        os.path.join(OUT_C1, "Fig3_future_0p4g(final)_2col.png"),
        "Fig3_future_0p4g(final)_2col.png",
    )
    publish_to_final(
        os.path.join(OUT_C1, "Fig3_future_full_kao(final)_2col.png"),
        "Fig3_future_full_kao(final)_2col.png",
    )
    publish_to_final(
        os.path.join(OUT_C1, "Fig3ver2_2col.png"),
        "Fig3ver2_2col.png",
    )
    publish_to_final(
        os.path.join(OUT_C1, "Fig3ver3_2col.png"),
        "Fig3ver3_2col.png",
    )
    publish_to_final(
        os.path.join(OUT_AGG, "onnail_vs_offnail_pooled(final).png"),
        "onnail_vs_offnail_pooled(final).png",
    )
    for csv_name in (
        "Fig3ver2_pad_trial_scores.csv",
        "Fig3ver2_pad_subject_medians.csv",
        "Fig3ver2_fingerpad_combined_points.csv",
        "Fig3ver2_fingerpad_box_stats.csv",
    ):
        publish_to_final(os.path.join(OUT_C1, csv_name), csv_name)


def publish_final2_figures():
    """Copy all-data combined figures into Final2(n=all in one)/ (and Final2/ if present)."""
    dests = []
    if os.path.isdir(OUT_FINAL2):
        dests.append(OUT_FINAL2)
    if os.path.isdir(OUT_FINAL2_NAMED):
        dests.append(OUT_FINAL2_NAMED)
    if not dests:
        os.makedirs(OUT_FINAL2_NAMED, exist_ok=True)
        dests.append(OUT_FINAL2_NAMED)
    copies = (
        ("Fig2_ontouch_vs_inair(full)_2col.png", "Fig2_ontouch_vs_inair_2col.png", OUT_C1),
        ("Fig3_future_0p4g(full)_2col.png", "Fig3_future_0p4g_2col.png", OUT_C1),
        ("Fig3_future_full_kao(full)_2col.png", "Fig3_future_full_kao_2col.png", OUT_C1),
        ("Fig3ver2_full_2col.png", "Fig3ver2_2col.png", OUT_C1),
        ("Fig3ver3_full_2col.png", "Fig3ver3_2col.png", OUT_C1),
        ("onnail_vs_offnail_pooled(full).png", "onnail_vs_offnail_pooled_2col.png", OUT_AGG),
    )
    for dest in dests:
        print(f"\n[Publishing] Copy figures to {os.path.basename(dest)}/ …")
        for src_name, dst_name, src_dir in copies:
            publish_to_final(
                os.path.join(src_dir, src_name),
                dst_name,
                dest_dir=dest,
            )


def generate_final2():
    print("\n===== Final2: all CurData combined (P61–P75 and P91–P105 at 0.16/0.4/0.6 g) =====")
    generate_fig2(full=True)
    generate_fig3(full=True)
    generate_fig3_full_kao(full=True)
    generate_fig3ver2(full=True)
    generate_fig3ver3(full=True)
    generate_pooled(full=True)
    publish_final2_figures()


def publish_final3_figures():
    """Copy cohort-split figures into ATDAnalysis/Final3/."""
    dests = [OUT_FINAL3]
    if os.path.isdir(OUT_FINAL3_NAMED):
        dests.append(OUT_FINAL3_NAMED)
    copies = (
        ("Fig2_ontouch_vs_inair(split)_2col.png", "Fig2_ontouch_vs_inair_2col.png", OUT_C1),
        ("Fig3_future_0p4g(split)_2col.png", "Fig3_future_0p4g_2col.png", OUT_C1),
        ("Fig3_future_full_kao(split)_2col.png", "Fig3_future_full_kao_2col.png", OUT_C1),
        ("Fig3ver2_split_2col.png", "Fig3ver2_2col.png", OUT_C1),
        ("Fig3ver3_split_2col.png", "Fig3ver3_2col.png", OUT_C1),
        ("onnail_vs_offnail_pooled(split).png", "onnail_vs_offnail_pooled_2col.png", OUT_AGG),
    )
    for dest in dests:
        print(f"\n[Publishing] Copy figures to {os.path.basename(dest)}/ …")
        for src_name, dst_name, src_dir in copies:
            publish_to_final(
                os.path.join(src_dir, src_name),
                dst_name,
                dest_dir=dest,
            )


def generate_final3():
    print(
        "\n===== Final3: P1–P46 at 0.07/1.0/1.4 g; "
        "P61–P75 + P91–P105 at 0.16/0.4/0.6 g ====="
    )
    generate_fig2(split=True)
    generate_fig3(split=True)
    generate_fig3_full_kao(split=True)
    generate_fig3ver2(split=True)
    generate_fig3ver3(split=True)
    generate_pooled(split=True)
    publish_final3_figures()


# =============================================================================
# 9. Final4 — overshoot / undershoot (In-air vs On-touch)
# =============================================================================
def _pid_num(s):
    digits = "".join(ch for ch in str(s) if ch.isdigit())
    return int(digits) if digits else 0


def _cohort_label(pid, partial, p04):
    if pid in p04:
        return "P91–P105"
    if pid in partial:
        return "P61–P75"
    return "P1–P46"


def _add_signed_error(df):
    out = df.copy()
    tgt = out["Target"].astype(float)
    rsp = out["Response"].astype(float)
    out["Signed_Error"] = rsp - tgt
    out["Signed_Pct"] = np.where(tgt == 0, np.nan, (rsp - tgt) / tgt * 100.0)
    out["Direction"] = np.where(
        out["Signed_Error"] > 0, "overshoot",
        np.where(out["Signed_Error"] < 0, "undershoot", "exact"),
    )
    return out


def _lme_condition_metric(df_in, force_val, sub_col, metric, ref_cond="In-air",
                          test_cond="On-touch (Mid)"):
    sub = df_in[np.isclose(df_in["Force_Val"], force_val)].dropna(
        subset=[sub_col, metric, "Condition"]
    )
    if sub.empty or sub["Condition"].nunique() < 2 or sub[sub_col].nunique() < 2:
        return None
    formula = f"{metric} ~ C(Condition, Treatment(reference='{ref_cond}'))"
    try:
        res = smf.mixedlm(formula, sub, groups=sub[sub_col]).fit(reml=True)
        col = f"C(Condition, Treatment(reference='{ref_cond}'))[T.{test_cond}]"
        if col not in res.pvalues.index:
            return None
        return {"p": float(res.pvalues[col]), "coef": float(res.params[col])}
    except Exception:
        return None


def _plot_signed_inair_vs_ontouch(
    df_subj, metric, ylabel, yticks, ylim, save_stem, outfile_name,
):
    """Fig2-style In-air vs On-touch boxes; one point per participant."""
    cond_list = [c for c in ["In-air", "On-touch (Mid)"]
                 if c in df_subj["Condition"].unique()]
    cond_colors = {
        "In-air":         S["IN_AIR"],
        "On-touch (Mid)": S["ON_TOUCH"],
    }
    df_plot = df_subj.copy()
    df_plot["Score"] = df_plot[metric]
    df_plot["Source"] = df_plot["Condition"]
    if "Participant" not in df_plot.columns:
        df_plot["Participant"] = df_plot[atd_c1.SUBJECT_COL]

    forces = sorted(df_plot["Force_Val"].unique())
    n_forces = len(forces)
    force_to_idx = {f: i for i, f in enumerate(forces)}
    df_plot = atd_c1.assign_fig3_plot_x(df_plot, force_to_idx, cond_list, n_forces)
    box_w = atd_c1.mpl_boxplot_width(n_forces)
    box_palette = {c: pale_box_face(cond_colors[c]) for c in cond_list}

    atd_c1.apply_plot_style()
    fig, ax = plt.subplots(figsize=atd_c1.FIG_SIZE)

    bp, box_positions, flat_flags, box_sources, box_forces = atd_c1.draw_fig3_boxplot(
        ax, df_plot, forces, cond_list, box_palette, box_w, hollow_source=None,
    )
    if bp is not None:
        atd_c1.resnap_fig3_boxplot_groups(bp, box_positions)
    atd_c1.style_filled_box_edges(ax)
    atd_c1.draw_fig3_stripplot(
        ax, df_plot, cond_list, cond_colors, box_w,
        brightness=S["SCATTER_HSB_BRIGHTNESS"],
        partial_subjects=atd_c1._PARTIAL_SUBJ,
    )
    atd_c1.lower_stripplot_zorder(ax)
    atd_c1.finalize_boxplot_lines(ax, median_color=ACCENT_RED, median_lw=2.0)
    atd_c1.finish_boxplot_styling(
        bp, flat_flags, box_sources, cond_list, hollow_source=None,
    )

    ax.axhline(0, color=BLACK, linestyle="--", linewidth=1.0, alpha=0.85, zorder=20)

    # LME brackets on the plotted subject means (* / ** / ***)
    y_ceiling = ylim[1]
    if bp is not None and box_positions:
        x_by = {}
        idx_by = {}
        for i, (x, src, fval) in enumerate(zip(box_positions, box_sources, box_forces)):
            x_by.setdefault(fval, {})[src] = x
            idx_by.setdefault(fval, {})[src] = i
        for fval in sorted(x_by):
            xs = x_by[fval]
            if "In-air" not in xs or "On-touch (Mid)" not in xs:
                continue
            stat = _lme_condition_metric(
                df_plot, fval, atd_c1.SUBJECT_COL, "Score",
            )
            if stat is None or stat["p"] >= 0.05:
                continue
            tops = []
            for c in ("In-air", "On-touch (Mid)"):
                if c in idx_by[fval]:
                    tops.append(atd_c1._condition_group_top_y(
                        df_plot, fval, c, bp, idx_by[fval][c],
                    ))
            if not tops:
                continue
            span = (yticks[-1] - yticks[0]) if len(yticks) > 1 else 10.0
            y_base = max(tops) + span * 0.03
            star = ("***" if stat["p"] < 0.001 else
                    "**" if stat["p"] < 0.01 else "*")
            text_top = atd_c1._add_condition_sig_bracket(
                ax, xs["In-air"], xs["On-touch (Mid)"], y_base, text=star,
            )
            y_ceiling = max(y_ceiling, text_top)

    xticklabels = [str(f) if "." in f"{f:g}" or f < 1 else f"{f:g}.0" for f in forces]
    xs = list(range(n_forces))
    ax.set_xlabel("Stimulus Force (g)", fontsize=FONT_LABEL, labelpad=atd_c1.FIG_AXIS_LABELPAD)
    ax.set_ylabel(ylabel, fontsize=FONT_LABEL, labelpad=atd_c1.FIG_AXIS_LABELPAD)
    ax.set_xlim(xs[0] - 0.5, xs[-1] + 0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(xticklabels, fontsize=FONT_TICK)
    ax.set_ylim(ylim[0], max(ylim[1], y_ceiling))
    ax.set_yticks(yticks)
    ax.tick_params(axis="y", labelsize=FONT_TICK)

    leg_handles = [
        mpatches.Patch(
            facecolor=pale_box_face(cond_colors[c]),
            edgecolor=BLACK, linewidth=BOX_LINEWIDTH,
            label=atd_c1.FIG2_COND_LABELS.get(c, c),
        )
        for c in cond_list
    ]
    atd_c1.add_legend_outside(
        fig, ax, leg_handles, ncol=2,
        top=atd_c1.FIG_LEGEND_TOP, bottom=atd_c1.FIG_LEGEND_BOTTOM,
    )
    sns.despine(ax=ax)
    y0, y1 = ax.get_ylim()
    tick_hi = max(t for t in yticks if t <= y1 + 1e-9)
    ax.spines["left"].set_bounds(y0, tick_hi)
    fig.canvas.draw()
    atd_c1.add_inward_tick_guides(ax, n_forces, x_positions=xs)
    ax.spines["left"].set_bounds(y0, tick_hi)

    out_c1 = os.path.join(OUT_C1, f"{save_stem}_2col.png")
    save_final(fig, out_c1)
    plt.close(fig)
    publish_to_final(out_c1, outfile_name, dest_dir=OUT_FINAL4)
    return out_c1


def generate_final4():
    print("\n===== Final4: overshoot / undershoot, In-air vs On-touch (all CurData) =====")
    sub_col = atd_c1.SUBJECT_COL
    partial = atd_c1._PARTIAL_SUBJ
    p04 = atd_c1._P04_ONLY_SUBJ

    trials = _add_signed_error(atd_c1.df_raw_full.copy())
    trials["Cohort"] = trials[sub_col].map(lambda s: _cohort_label(s, partial, p04))
    trials["ConditionLabel"] = trials["Condition"].replace({
        "On-touch (Mid)": "On-touch",
    })
    _print_cohort_n(trials)

    trial_cols = [
        sub_col, "Cohort", "Condition", "ConditionLabel", "Area", "Force",
        "Force_Val", "Target", "Response", "Signed_Error", "Signed_Pct", "Direction",
    ]
    trial_cols = [c for c in trial_cols if c in trials.columns]
    trial_out = trials[trial_cols].copy()
    trial_out = trial_out.sort_values(
        [sub_col, "Condition", "Force_Val", "Area"],
        key=lambda col: col.map(_pid_num) if col.name == sub_col else col,
    )

    gcols = [sub_col, "Cohort", "Condition", "ConditionLabel", "Force", "Force_Val"]
    subj_force = (
        trials.groupby(gcols, as_index=False)
        .agg(
            n_trials=("Signed_Error", "size"),
            n_overshoot=("Direction", lambda s: int((s == "overshoot").sum())),
            n_undershoot=("Direction", lambda s: int((s == "undershoot").sum())),
            n_exact=("Direction", lambda s: int((s == "exact").sum())),
            mean_signed_error=("Signed_Error", "mean"),
            median_signed_error=("Signed_Error", "median"),
            mean_signed_pct=("Signed_Pct", "mean"),
            median_signed_pct=("Signed_Pct", "median"),
        )
    )
    over_mag = (
        trials[trials["Direction"] == "overshoot"]
        .groupby([sub_col, "Condition", "Force_Val"])["Signed_Error"]
        .mean()
        .rename("mean_overshoot")
    )
    under_mag = (
        trials[trials["Direction"] == "undershoot"]
        .groupby([sub_col, "Condition", "Force_Val"])["Signed_Error"]
        .mean()
        .rename("mean_undershoot")
    )
    subj_force = (
        subj_force.merge(over_mag, how="left",
                         on=[sub_col, "Condition", "Force_Val"])
        .merge(under_mag, how="left",
               on=[sub_col, "Condition", "Force_Val"])
    )
    subj_force = subj_force.sort_values(
        [sub_col, "Condition", "Force_Val"],
        key=lambda col: col.map(_pid_num) if col.name == sub_col else col,
    )

    gcols_c = [sub_col, "Cohort", "Condition", "ConditionLabel"]
    subj_cond = (
        trials.groupby(gcols_c, as_index=False)
        .agg(
            n_trials=("Signed_Error", "size"),
            n_overshoot=("Direction", lambda s: int((s == "overshoot").sum())),
            n_undershoot=("Direction", lambda s: int((s == "undershoot").sum())),
            n_exact=("Direction", lambda s: int((s == "exact").sum())),
            mean_signed_error=("Signed_Error", "mean"),
            median_signed_error=("Signed_Error", "median"),
            mean_signed_pct=("Signed_Pct", "mean"),
            median_signed_pct=("Signed_Pct", "median"),
        )
    )
    subj_cond = subj_cond.sort_values(
        [sub_col, "Condition"],
        key=lambda col: col.map(_pid_num) if col.name == sub_col else col,
    )

    lme_rows = []
    for fval in sorted(subj_force["Force_Val"].unique()):
        for metric, label in (
            ("mean_signed_error", "signed_error"),
            ("mean_signed_pct", "signed_pct"),
        ):
            tmp = subj_force.rename(columns={metric: "Score"})
            stat = _lme_condition_metric(tmp, fval, sub_col, "Score")
            lme_rows.append({
                "force_g": float(fval),
                "metric": label,
                "comparison": "On-touch vs In-air",
                "coef_ontouch_minus_inair": None if stat is None else stat["coef"],
                "p": None if stat is None else stat["p"],
            })
    lme_df = pd.DataFrame(lme_rows)

    csvs = {
        "trial_signed_error.csv": trial_out,
        "subject_force_condition.csv": subj_force,
        "subject_condition.csv": subj_cond,
        "lme_inair_vs_ontouch.csv": lme_df,
    }
    print("\n[Publishing] Final4 tables …")
    for name, frame in csvs.items():
        dest = os.path.join(OUT_FINAL4, name)
        frame.to_csv(dest, index=False)
        print(f"  Wrote → {dest}  ({len(frame)} rows)")

    df_plot = subj_force.rename(columns={
        "mean_signed_error": "Signed_Error",
        "mean_signed_pct": "Signed_Pct",
    }).copy()
    df_plot["Participant"] = df_plot[sub_col]

    print("\n[Fig] Signed error (Response − Target), In-air vs On-touch …")
    _plot_signed_inair_vs_ontouch(
        df_plot,
        metric="Signed_Error",
        ylabel="Signed error (Response − Target)",
        yticks=[-8, -6, -4, -2, 0, 2],
        ylim=(-8.5, 3.5),
        save_stem="Fig4_overshoot_counts",
        outfile_name="Fig4_overshoot_counts_2col.png",
    )

    print("\n[Fig] Signed error (% of target), In-air vs On-touch …")
    _plot_signed_inair_vs_ontouch(
        df_plot,
        metric="Signed_Pct",
        ylabel="Signed error (% of target)",
        yticks=[-100, -80, -60, -40, -20, 0, 20, 40],
        ylim=(-105, 45),
        save_stem="Fig4_overshoot_pct",
        outfile_name="Fig4_overshoot_pct_2col.png",
    )


# =============================================================================
# 8. Run all
# =============================================================================
if __name__ == "__main__":
    import sys
    print("=" * 60)
    print("Rendering final figures with unified style …")
    print(f"On-touch blue: {ON_TOUCH_BLUE}")
    print(f"OUT_C1   → {OUT_C1}")
    print(f"OUT_AGG  → {OUT_AGG}")
    print(f"OUT_FINAL → {OUT_FINAL}")
    print("=" * 60)
    run_all = "--all" in sys.argv
    exclusive = ("--final2", "--final3", "--final4")
    if run_all or "--final" in sys.argv or (
        not run_all and not any(f in sys.argv for f in exclusive)
    ):
        generate_fig2()
        generate_fig3()
        generate_fig3_full_kao()
        generate_fig3ver2()
        generate_fig3ver3()
        generate_pooled()
        publish_final_figures()
    if run_all or "--final2" in sys.argv:
        generate_final2()
    if run_all or "--final3" in sys.argv:
        generate_final3()
    if "--final4" in sys.argv:
        generate_final4()
    print("\nDone.")
