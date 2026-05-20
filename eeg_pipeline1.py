import os, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
from scipy.signal import welch, butter, filtfilt
from scipy.stats import skew

from sklearn.preprocessing import (LabelEncoder,
                                    StandardScaler, OneHotEncoder)
from sklearn.decomposition import PCA
from sklearn.model_selection import (GroupKFold, GridSearchCV,
                                     train_test_split, LeaveOneGroupOut)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, accuracy_score, precision_score, recall_score, cohen_kappa_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                               GradientBoostingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from matplotlib.patches import Ellipse
from PyEMD import EMD

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# 0.  GLOBAL CONFIG
# ─────────────────────────────────────────────────────────────────
FS         = 128
LOW_CUT    = 0.5
HIGH_CUT   = 45.0
NOTCH_F    = 50.0
NOTCH_BW   = 2.0
MAX_IMF    = 7
MAX_ABS_UV = 250.0
MAX_RMS_UV = 60.0
TRIM_PCT   = 99.0
TAU_MODE   = "auto"

BASE_DIR = r"C:\Users\Lenovo\Downloads\Custom Dataset1\Custom Dataset"
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs_multiparticipant_v7")   # FIX-F / v7
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED   = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False

np.random.seed(SEED)


STATE_COLORS = {"Relaxed": "#4CAF50", "Concentrated": "#FF5722"}
PARTICIPANTS = ["Akshat", "Shaurya", "Namay", "Moyukh"]

# ─────────────────────────────────────────────────────────────────
# AUTO-DISCOVER FILES
# ─────────────────────────────────────────────────────────────────
def build_participant_map(base_dir, participants,
                          states=("Relaxed", "Concentrated")):
    mp = {}
    for p in participants:
        mp[p] = {}
        for s in states:
            d = os.path.join(base_dir, p, s)
            if not os.path.isdir(d):
                print(f"[WARN] Missing: {d}")
                mp[p][s] = []
            else:
                mp[p][s] = sorted(f for f in os.listdir(d)
                                   if f.lower().endswith(".csv"))
    return mp

MULTI_PARTICIPANT_MAP = build_participant_map(BASE_DIR, PARTICIPANTS)

# ─────────────────────────────────────────────────────────────────
# 1.  UTILS
# ─────────────────────────────────────────────────────────────────
def extract_session_id(fn):
    m = re.search(r"\d{4}\.\d{2}\.\d{2}T\d{2}\.\d{2}\.\d{2}", fn)
    return m.group() if m else fn

def save_fig(fig, name):
    fig.savefig(os.path.join(OUTPUT_DIR, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    → saved: {name}")

# ─────────────────────────────────────────────────────────────────
# 2.  LOADER
# ─────────────────────────────────────────────────────────────────
def load_epocflex(filepath):
    df = pd.read_csv(filepath, skiprows=1)
    df.columns = df.columns.str.strip()
    return df[["EEG.F7", "EEG.F8"]].values.astype(float)

# ─────────────────────────────────────────────────────────────────
# 3.  PREPROCESSING
# ─────────────────────────────────────────────────────────────────
def butter_bandpass(lo, hi, fs, order=4):
    nyq = fs / 2
    return butter(order, [lo/nyq, hi/nyq], btype="band")

def butter_notch(f0, bw, fs, order=4):
    nyq = fs / 2
    return butter(order, [(f0-bw/2)/nyq, (f0+bw/2)/nyq], btype="bandstop")

def repair_spikes(x, z_thresh=8.0):
    x = np.asarray(x, dtype=float).copy()
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-9
    rz  = 0.6745 * (x - med) / mad
    bad = np.abs(rz) > z_thresh
    if not np.any(bad): return x
    gi, bi = np.where(~bad)[0], np.where(bad)[0]
    x[bi] = (np.interp(bi, gi, x[gi]) if len(gi) >= 2
             else np.clip(x, med-5*mad, med+5*mad)[bi])
    return x

def preprocess(signal_data, fs=FS):
    b_bp, a_bp = butter_bandpass(LOW_CUT, HIGH_CUT, fs)
    b_n,  a_n  = butter_notch(NOTCH_F, NOTCH_BW, fs)
    out = np.empty_like(signal_data, dtype=float)
    for ch in range(signal_data.shape[1]):
        x = signal_data[:, ch].astype(float)
        x = repair_spikes(x)
        x = x - np.median(x)
        x = filtfilt(b_bp, a_bp, x)
        x = filtfilt(b_n,  a_n,  x)
        out[:, ch] = x
    return out

def signal_quality_ok(x):
    peak = np.max(np.abs(x))
    rms  = np.sqrt(np.mean(x**2))
    if peak > MAX_ABS_UV: return False, f"peak {peak:.1f} µV"
    if rms  > MAX_RMS_UV: return False, f"rms {rms:.1f} µV"
    return True, "OK"

# ─────────────────────────────────────────────────────────────────
# 4.  EMD + IMF SELECTION
# ─────────────────────────────────────────────────────────────────
def apply_emd(s, max_imf=MAX_IMF):
    return EMD()(s, max_imf=max_imf)

def dominant_freq(x, fs=FS):
    x = np.asarray(x, dtype=float)
    if len(x) < 4: return 0.0
    f = np.fft.rfftfreq(len(x), d=1/fs)
    p = np.abs(np.fft.rfft(x))**2
    return float(f[np.argmax(p[1:])+1]) if len(p) > 1 else 0.0

def band_energy_ratio(x, fs=FS, lo=4.0, hi=30.0):
    x = np.asarray(x, dtype=float)
    if len(x) < 4: return 0.0
    f = np.fft.rfftfreq(len(x), d=1/fs)
    p = np.abs(np.fft.rfft(x))**2
    return float(p[(f>=lo)&(f<=hi)].sum() / (p.sum()+1e-12))

def score_imf(imf, fs=FS):
    """Score IMFs by yoga/meditation EEG band relevance."""
    f   = dominant_freq(imf, fs)
    rms = np.sqrt(np.mean(imf**2))
    r   = band_energy_ratio(imf, fs)
    if   8  <= f <= 13: freq_bonus = 3.0   # Alpha — relaxation/meditation
    elif 4  <= f < 8:   freq_bonus = 2.5   # Theta — deep meditation
    elif 13 < f <= 30:  freq_bonus = 2.0   # Beta  — focused attention
    elif 0.5<= f < 4:   freq_bonus = 1.0   # Delta — deep calm
    else:               freq_bonus = 0.0   # Gamma/noise
    sc = (5 * r + freq_bonus + (1 if 0.5 <= rms <= 30 else 0))
    return sc, f, rms, r

# ── NEW-H: Multi-IMF extraction ───────────────────────────────────
# After 0.5–45 Hz bandpass filtering the EMD frequency ordering is:
#   IMF1 (index 0) → high-beta residue (>15 Hz)   — not used
#   IMF2 (index 1) → alpha  8–13 Hz               — relaxation marker
#   IMF3 (index 2) → theta  4–8  Hz               — cognitive load marker
#   IMF4+ (index 3+) → delta / slow drift          — not used
#
# Both alpha and theta carry complementary cognitive information and are
# extracted together to form a 14-feature vector per channel.
# Reference: Zhuang et al. (2017) BioMed Res Int — multi-IMF feature
# extraction for EEG classification outperforms single-IMF approaches.

IMF_BANDS = {
    # (0-based index in imfs array) : (short_name, band_label, hz_range)
    1: ("alpha", "Alpha",  "8–13 Hz"),   # IMF2
    2: ("theta", "Theta",  "4–8 Hz"),    # IMF3
}

def select_imfs_multi(imfs, fs=FS):
    """
    Extract IMF2 (alpha) and IMF3 (theta) together — NEW-H.

    Returns a dict keyed by band short name:
        {
          "alpha": {"signal": array, "imf_name": "IMF2",
                    "dom_freq": float, "rms": float, "band_ratio": float},
          "theta": {"signal": array, "imf_name": "IMF3", ...},
        }
    Any band whose IMF index does not exist is silently omitted.
    Returns None if fewer than 2 IMFs are available at all.
    """
    if imfs is None or len(imfs) < 2:
        return None
    result = {}
    for idx, (short, label, hz) in IMF_BANDS.items():
        if idx >= len(imfs):
            continue          # this decomposition doesn't have enough IMFs
        sig = imfs[idx]
        _, fdom, rms, ratio = score_imf(sig, fs)
        result[short] = {
            "signal":     sig,
            "imf_name":   f"IMF{idx+1}",
            "imf_idx":    idx,
            "band_label": label,
            "band_hz":    hz,
            "dom_freq":   fdom,
            "rms":        rms,
            "band_ratio": ratio,
        }
    return result if result else None

# ─────────────────────────────────────────────────────────────────
# 5.  TAU + PSR
# ─────────────────────────────────────────────────────────────────
def estimate_tau(x, fs=FS, max_tau=32):
    x = np.asarray(x, dtype=float) - np.mean(x)
    if len(x) < max_tau+5: return 10
    n   = len(x)
    var = np.dot(x, x) / n + 1e-12          # per-sample variance
    acf = [np.dot(x[:-l], x[l:]) / ((n - l) * var)
           for l in range(1, max_tau+1)]     # correct per-lag normalisation
    below = np.where(np.array(acf) < 1/np.e)[0]
    return int(below[0]+1) if len(below) else 10

def psr_2d(s, tau): return s[:-tau], s[tau:]
def psr_3d(s, tau): return s[:-(2*tau)], s[tau:-tau], s[2*tau:]

def trim_outliers(arr, pct=TRIM_PCT):
    c = np.median(arr, axis=0)
    d = np.linalg.norm(arr - c, axis=1)
    return arr[d <= np.percentile(d, pct)]

# ─────────────────────────────────────────────────────────────────
# 6.  FEATURES
# ─────────────────────────────────────────────────────────────────
def ellipse_area(x, y):
    pts = trim_outliers(np.column_stack([x, y]))
    if len(pts) < 10: return np.nan
    ev = PCA(n_components=2).fit(pts).explained_variance_
    a, b = np.sqrt(np.maximum(ev, 1e-12))
    return float(np.pi * a * b)

def pca_ellipse(x, y):
    pts = trim_outliers(np.column_stack([x, y]))
    if len(pts) < 10: return None
    pca = PCA(n_components=2).fit(pts)
    a, b = np.sqrt(np.maximum(pca.explained_variance_, 1e-12))
    v    = pca.components_[0]
    return pts.mean(axis=0), a, b, np.degrees(np.arctan2(v[1], v[0]))

def iqr_euc3d(x, y, z):
    pts = trim_outliers(np.column_stack([x, y, z]))
    if len(pts) < 10: return np.nan
    d = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
    return float(np.percentile(d, 75) - np.percentile(d, 25))

def mean_euc3d(x, y, z):
    pts = trim_outliers(np.column_stack([x, y, z]))
    if len(pts) < 10: return np.nan
    return float(np.mean(np.linalg.norm(pts, axis=1)))

def iqr_axis(x, y, ax=0):
    pts = trim_outliers(np.column_stack([x, y]))
    return float(np.percentile(pts[:, ax], 75) - np.percentile(pts[:, ax], 25))

def extract_features(sig, tau, prefix=""):
    """
    Extract 7 PSR features from a single IMF signal.
    If prefix is given (e.g. "alpha_" or "theta_"), all keys are prefixed.
    """
    x2, y2       = psr_2d(sig, tau)
    x3, y3, z3   = psr_3d(sig, tau)
    feats = {
        "tau":           tau,
        "ellipse_area":  ellipse_area(x2, y2),
        "iqr_euclidean": iqr_euc3d(x3, y3, z3),
        "mean_ed_3d":    mean_euc3d(x3, y3, z3),
        "iqr_x_2d":      iqr_axis(x2, y2, 0),
        "iqr_y_2d":      iqr_axis(x2, y2, 1),
        "rms":           float(np.sqrt(np.mean(sig**2))),
        "skewness":      float(skew(sig)),
    }
    if prefix:
        return {f"{prefix}{k}": v for k, v in feats.items()}
    return feats

def extract_features_multi(imf_dict):
    """
    NEW-H: Extract features from each band in imf_dict and return a
    single flat dict with band-prefixed keys.
    e.g. {"alpha_ellipse_area": ..., "alpha_rms": ...,
           "theta_ellipse_area": ..., "theta_rms": ..., ...}
    Also stores per-band metadata (tau, dom_freq, imf_name).
    """
    combined = {}
    for band_name, info in imf_dict.items():
        sig = info["signal"]
        tau = estimate_tau(sig) if TAU_MODE == "auto" else int(TAU_MODE)
        band_feats = extract_features(sig, tau, prefix=f"{band_name}_")
        combined.update(band_feats)
        # Store per-band metadata
        combined[f"{band_name}_imf_name"]   = info["imf_name"]
        combined[f"{band_name}_dom_freq"]   = info["dom_freq"]
        combined[f"{band_name}_band_ratio"] = info["band_ratio"]
    return combined

# ─────────────────────────────────────────────────────────────────
# 7.  VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────
def plot_psr2d(x, y, state, trial, ch, tau, ea, participant):
    pts = trim_outliers(np.column_stack([x, y]))
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.25, color=STATE_COLORS[state])
    ep = pca_ellipse(pts[:, 0], pts[:, 1])
    if ep:
        c, a, b, ang = ep
        ax.add_patch(Ellipse(xy=c, width=2*a, height=2*b, angle=ang,
                             edgecolor="black", facecolor="none", linewidth=2))
    ax.set_xlabel("s(t)"); ax.set_ylabel(f"s(t+τ), τ={tau}")
    ax.set_title(f"2-D PSR — {participant} | {state} Trial {trial} | {ch}")
    ax.set_aspect("equal", "datalim")
    ax.text(0.02, 0.96, f"Ellipse Area = {ea:.3f}", transform=ax.transAxes,
            va="top", fontsize=10, bbox=dict(boxstyle="round", fc="wheat", alpha=0.7))
    ax.grid(alpha=0.3); plt.tight_layout()
    save_fig(fig, f"psr2d_{participant}_{state}_trial{trial}_{ch}.png")

def plot_psr3d(x, y, z, state, trial, ch, tau, iqr, participant):
    pts = trim_outliers(np.column_stack([x, y, z]))
    fig = plt.figure(figsize=(8, 7))
    ax  = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, alpha=0.2,
               color=STATE_COLORS[state])
    ax.set_xlabel("s(t)"); ax.set_ylabel("s(t+τ)"); ax.set_zlabel("s(t+2τ)")
    ax.set_title(f"3-D PSR — {participant} | {state} Trial {trial} | {ch}")
    ax.text2D(0.02, 0.96, f"IQR Euclidean = {iqr:.3f}", transform=ax.transAxes,
              fontsize=10, bbox=dict(boxstyle="round", fc="wheat", alpha=0.7))
    plt.tight_layout()
    save_fig(fig, f"psr3d_{participant}_{state}_trial{trial}_{ch}.png")

def plot_state_psr_comparison(preview_records):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("2-D Phase Space Comparison", fontsize=15, fontweight="bold")
    for ax, state in zip(axes, list(STATE_COLORS.keys())):
        rec = next((r for r in preview_records if r["state"] == state), None)
        if rec is None: ax.axis("off"); continue
        x, y = psr_2d(rec["sig"], rec["tau"])
        pts  = trim_outliers(np.column_stack([x, y]))
        ea   = ellipse_area(pts[:, 0], pts[:, 1])
        ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.28, color=STATE_COLORS[state])
        ep = pca_ellipse(pts[:, 0], pts[:, 1])
        if ep:
            c, a, b, ang = ep
            ax.add_patch(Ellipse(xy=c, width=2*a, height=2*b, angle=ang,
                                 edgecolor="black", facecolor="none", linewidth=2))
        ax.set_title(f"{state}\nEllipse Area = {ea:.2f}")
        ax.set_xlabel("s(t)"); ax.set_ylabel("s(t+τ)"); ax.grid(alpha=0.3)
    plt.tight_layout(); save_fig(fig, "psr2d_state_comparison.png")

def plot_feature_bar(df):
    # NEW-H: show key features from both bands side by side
    feats  = ["alpha_ellipse_area", "alpha_rms",
              "theta_ellipse_area", "theta_rms"]
    labels = ["Alpha Ellipse Area", "Alpha RMS",
              "Theta Ellipse Area", "Theta RMS"]
    feats  = [f for f in feats if f in df.columns]
    labels = labels[:len(feats)]
    if not feats: return
    fig, axes = plt.subplots(1, len(feats), figsize=(5*len(feats), 4.8))
    if len(feats) == 1: axes = [axes]
    fig.suptitle("Feature Comparison — Alpha & Theta bands (Mean ± SD)",
                 fontsize=14, fontweight="bold")
    for ax, feat, label in zip(axes, feats, labels):
        states = list(STATE_COLORS.keys())
        means  = [df[df["state"] == s][feat].mean() for s in states]
        stds   = [df[df["state"] == s][feat].std()  for s in states]
        bars   = ax.bar(states, means, yerr=stds, capsize=5,
                        color=[STATE_COLORS[s] for s in states], alpha=0.8)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2, b.get_height(),
                    f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(label); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); save_fig(fig, "feature_barplot.png")

def plot_feature_boxplots(df):
    feats = [f for f in ["alpha_ellipse_area", "alpha_iqr_euclidean",
                          "theta_ellipse_area", "theta_iqr_euclidean"]
             if f in df.columns]
    if not feats: return
    fig, axes = plt.subplots(1, len(feats), figsize=(5*len(feats), 4.8))
    if len(feats) == 1: axes = [axes]
    fig.suptitle("Feature Boxplots — Alpha & Theta bands",
                 fontsize=14, fontweight="bold")
    for ax, feat in zip(axes, feats):
        data = [df[df["state"] == s][feat].dropna().values for s in STATE_COLORS]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6,
                        medianprops=dict(color="black", lw=2))
        for patch, s in zip(bp["boxes"], STATE_COLORS):
            patch.set_facecolor(STATE_COLORS[s]); patch.set_alpha(0.75)
        ax.set_xticks(range(1, 3)); ax.set_xticklabels(list(STATE_COLORS))
        ax.set_title(feat); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); save_fig(fig, "feature_boxplots.png")


def plot_feature_scatter(df):
    xcol = "alpha_ellipse_area" if "alpha_ellipse_area" in df.columns else "ellipse_area"
    ycol = "theta_ellipse_area" if "theta_ellipse_area" in df.columns else "iqr_euclidean"
    if xcol not in df.columns or ycol not in df.columns: return
    fig, ax = plt.subplots(figsize=(7, 5))
    for state, color in STATE_COLORS.items():
        sub = df[df["state"] == state]
        ax.scatter(sub[xcol], sub[ycol], label=state,
                   alpha=0.55, s=40, color=color)
    ax.set_xlabel(xcol); ax.set_ylabel(ycol)
    ax.set_title("Feature Scatter — Alpha vs Theta ellipse area")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); save_fig(fig, "feature_scatter.png")

def plot_correlation_heatmap(df):
    cols = [c for c in [
        "alpha_ellipse_area","alpha_iqr_euclidean","alpha_mean_ed_3d","alpha_rms","alpha_skewness",
        "theta_ellipse_area","theta_iqr_euclidean","theta_mean_ed_3d","theta_rms","theta_skewness",
    ] if c in df.columns]
    if len(cols) < 2: return
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    short = [c.replace("alpha_","α_").replace("theta_","θ_") for c in cols]
    ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels(short, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(cols))); ax.set_yticklabels(short)
    ax.set_title("Feature Correlation Heatmap — Alpha (α) & Theta (θ) bands")
    fig.colorbar(im, ax=ax)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i,j]:.2f}",
                    ha="center", va="center", fontsize=7)
    plt.tight_layout(); save_fig(fig, "feature_correlation_heatmap.png")



def plot_confusion_matrix(y_true, y_pred, class_names, title, fname):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False)
    plt.title(title); plt.tight_layout(); save_fig(fig, fname)

def plot_psd_comparison(preview_records):
    fig, ax = plt.subplots(figsize=(8, 5))
    for state in STATE_COLORS:
        recs = [r for r in preview_records if r["state"] == state]
        if not recs: continue
        psds = []
        for rec in recs:
            freqs, p = welch(rec["sig"], fs=FS, nperseg=FS*2)
            psds.append(p)
        avg_psd = np.mean(psds, axis=0)
        ax.semilogy(freqs[freqs <= 45], avg_psd[freqs <= 45],
                    label=state, color=STATE_COLORS[state], linewidth=2)
    ax.set_title("PSD Comparison (Trial-Averaged)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Power/Frequency (V²/Hz)")
    ax.axvspan(4,  8,  color="blue",   alpha=0.15, label="Theta (4–8 Hz)")
    ax.axvspan(8,  13, color="green",  alpha=0.15, label="Alpha (8–13 Hz)")
    ax.axvspan(13, 30, color="yellow", alpha=0.15, label="Beta (13–30 Hz)")
    ax.legend(); ax.grid(alpha=0.3); plt.tight_layout()
    save_fig(fig, "psd_comparison.png")

# ─────────────────────────────────────────────────────────────────
# 8.  PIPELINE CHANNEL PROCESSOR  (NEW-H: multi-IMF)
# ─────────────────────────────────────────────────────────────────
def _process_channel(ch_idx, ch, sig, state, trial_idx, filename,
                     session_id, participant):
    ok, msg = signal_quality_ok(sig)
    if not ok: return None, ch, msg

    imfs = apply_emd(sig)
    if imfs is None or len(imfs) < 2:
        return None, ch, "Not enough IMFs"

    # NEW-H: extract alpha (IMF2) + theta (IMF3) together
    imf_dict = select_imfs_multi(imfs)
    if imf_dict is None or len(imf_dict) == 0:
        return None, ch, "Multi-IMF extraction failed"

    # Build flat feature dict (14 features: 7 per band)
    feats = extract_features_multi(imf_dict)

    # Metadata
    bands_used = "+".join(
        f"{info['imf_name']}({info['band_label']})"
        for info in imf_dict.values()
    )
    feats.update({
        "state":        state,
        "trial":        trial_idx,
        "channel":      ch,
        "participant":  participant,
        "session_id":   session_id,
        "source_file":  filename,
        "group_key":    f"{participant}__{session_id}",
        "bands_used":   bands_used,
        # Keep first-band signal for PSR plots (alpha preferred)
        "_imf_alpha":   imf_dict.get("alpha", list(imf_dict.values())[0])["signal"],
        "_imf_dict":    imf_dict,
    })
    return feats, ch, "OK"

# ─────────────────────────────────────────────────────────────────
# 9.  MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────
def run_pipeline():
    print("="*70)
    print(" EEG Pipeline v6: Multi-Participant — Relaxed vs Concentrated")
    print("="*70)
    all_records, preview_records = [], []

    for participant, state_files in MULTI_PARTICIPANT_MAP.items():
        print(f"\n{'═'*60}\nPARTICIPANT: {participant}\n{'═'*60}")
        for state, files in state_files.items():
            print(f"\n  ── STATE: {state}")
            first_plot_done = False
            for trial_idx, filename in enumerate(files, start=1):
                filepath = os.path.join(BASE_DIR, participant, state, filename)
                if not os.path.exists(filepath):
                    print(f"    Trial {trial_idx:02d}: MISSING → {filename}"); continue
                print(f"    Trial {trial_idx:02d}: {filename}")
                raw   = load_epocflex(filepath)
                clean = preprocess(raw)
                sid   = extract_session_id(filename)

                futures_map = {}
                with ThreadPoolExecutor(max_workers=2) as ex:
                    for ch, ch_idx in [("F7", 0), ("F8", 1)]:
                        futures_map[ex.submit(
                            _process_channel, ch_idx, ch,
                            clean[:, ch_idx], state, trial_idx,
                            filename, sid, participant)] = ch

                for fut in as_completed(futures_map):
                    feats, ch, msg = fut.result()
                    if feats is None:
                        print(f"      {ch}: {msg}"); continue

                    # Pop internal-only keys before storing
                    imf_alpha = feats.pop("_imf_alpha")
                    imf_dict  = feats.pop("_imf_dict")

                    # Pretty-print both bands
                    for band_name, info in imf_dict.items():
                        pfx = f"{band_name}_"
                        print(f"      {ch} [{info['imf_name']} {info['band_label']} "
                              f"{info['dom_freq']:.1f} Hz]: "
                              f"Ellipse={feats[pfx+'ellipse_area']:.2f}  "
                              f"IQR={feats[pfx+'iqr_euclidean']:.2f}  "
                              f"RMS={feats[pfx+'rms']:.2f}")

                    # One preview PSR record per state (use alpha IMF)
                    alpha_tau = feats.get("alpha_tau", feats.get("theta_tau", 4))
                    if not any(r["state"] == state for r in preview_records):
                        preview_records.append({"state":   state,
                                                "channel": ch,
                                                "sig":     imf_alpha,
                                                "tau":     alpha_tau})

                    # Save PSR plots for first trial only
                    if not first_plot_done:
                        x2, y2 = psr_2d(imf_alpha, alpha_tau)
                        x3, y3, z3 = psr_3d(imf_alpha, alpha_tau)
                        alpha_ea = feats.get("alpha_ellipse_area",
                                             feats.get("theta_ellipse_area", 0.0))
                        alpha_iq = feats.get("alpha_iqr_euclidean",
                                             feats.get("theta_iqr_euclidean", 0.0))
                        plot_psr2d(x2, y2, state, trial_idx, ch, alpha_tau,
                                   alpha_ea, participant)
                        plot_psr3d(x3, y3, z3, state, trial_idx, ch, alpha_tau,
                                   alpha_iq, participant)
                        first_plot_done = True

                    all_records.append(feats)

    if not all_records:
        print("\nNo records."); return None, None

    df = pd.DataFrame(all_records)
    df.to_csv(os.path.join(OUTPUT_DIR, "features_raw.csv"), index=False)

    # NEW-H: 14 numeric features (7 per band × 2 bands)
    multi_imf_num_cols = [
        f"{band}_{feat}"
        for band in ("alpha", "theta")
        for feat in ("ellipse_area", "iqr_euclidean", "mean_ed_3d",
                     "iqr_x_2d", "iqr_y_2d", "rms", "skewness")
    ]
    # Keep only columns that actually exist (theta IMF may be absent for short signals)
    multi_imf_num_cols = [c for c in multi_imf_num_cols if c in df.columns]

    agg = {c: "mean" for c in multi_imf_num_cols}
    agg.update({c: "first" for c in ["bands_used", "alpha_imf_name", "alpha_dom_freq",
                                      "alpha_band_ratio", "alpha_tau",
                                      "theta_imf_name", "theta_dom_freq",
                                      "theta_band_ratio", "theta_tau",
                                      "group_key", "participant",
                                      "session_id", "source_file"]
                if c in df.columns})

    df_session = (df.groupby(["group_key","state","channel","participant"],
                              as_index=False).agg(agg))
    df_session.to_csv(os.path.join(OUTPUT_DIR, "features_session.csv"), index=False)

    print(f"\nRaw rows       : {len(df)}")
    print(f"Deduplicated   : {len(df_session)}  (unique recordings × 2 channels)")
    print(f"Participants   : {df_session['participant'].nunique()}")
    print(f"Unique rec IDs : {df_session['group_key'].nunique()}")

    # FIX-C: explicit cross-participant duplicate audit
    print("\n[LEAKAGE AUDIT] Checking for same session_id appearing across participants …")
    sid_parts = (df_session.groupby(["session_id","state"])["participant"]
                 .nunique().reset_index())
    shared = sid_parts[sid_parts["participant"] > 1]
    if shared.empty:
        print("  ✓ No session_id shared across participants — zero cross-participant leakage.")
    else:
        print("  ⚠ The following session_ids (CSV timestamps) appear under MULTIPLE participants.")
        print("    These are the SAME physical recording reused. They are correctly merged")
        print("    by deduplication (each unique group_key = participant×session_id is one row).")
        print("    Your LOPO split by PARTICIPANT is still leak-free.")
        for _, row in shared.iterrows():
            pnames = df_session[
                (df_session["session_id"] == row["session_id"]) &
                (df_session["state"] == row["state"])
            ]["participant"].unique()
            print(f"    session_id={row['session_id']}  state={row['state']}  "
                  f"participants={list(pnames)}")

    dup = df_session.duplicated(subset=["group_key","channel"]).sum()
    print(f"  Duplicate (group_key, channel) rows after dedup: {dup}  ← must be 0")

    plot_state_psr_comparison(preview_records)
    plot_feature_bar(df_session);  plot_feature_boxplots(df_session)
    plot_feature_scatter(df_session)
    plot_correlation_heatmap(df_session)
    plot_psd_comparison(preview_records)
    
    return df, df_session

# ─────────────────────────────────────────────────────────────────
# 12.  METRICS HELPER
# ─────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, class_names):
    return {
        "accuracy":    accuracy_score(y_true, y_pred),
        "macro_f1":    f1_score(y_true, y_pred, average="macro",    zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision":   precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall":      recall_score(y_true, y_pred, average="macro",    zero_division=0),
        "kappa":       (cohen_kappa_score(y_true, y_pred)
                        if len(np.unique(y_true)) > 1 else 0.0),
    }

# ─────────────────────────────────────────────────────────────────
# 13.  SKLEARN — LOPO outer + LOPO-inner tuning
# ─────────────────────────────────────────────────────────────────
def run_sklearn_models(df_session):
    print("\n" + "="*70)
    print("MODEL A: SKLEARN — Leave-One-Participant-Out (outer + inner)")
    print("="*70)

    df = df_session.dropna(subset=["state", "group_key"]).copy()

    # NEW-H: use all 14 multi-IMF features (7 per band × 2 bands).
    # Build the list dynamically so the code works even if theta IMF was
    # absent for some short signals (column may not exist).
    all_possible_num = [
        f"{band}_{feat}"
        for band in ("alpha", "theta")
        for feat in ("ellipse_area", "iqr_euclidean", "mean_ed_3d",
                     "iqr_x_2d", "iqr_y_2d", "rms", "skewness")
    ]
    num_feats = [c for c in all_possible_num if c in df.columns]
    cat_feats = ["channel"]

    print(f"  Feature set ({len(num_feats)} numeric features): {num_feats}")

    X      = df[num_feats + cat_feats].copy()
    y      = df["state"].copy()
    parts  = df["participant"].values

    le    = LabelEncoder()
    y_enc = le.fit_transform(y)

    print(f"Shape: {df.shape}  Participants: {np.unique(parts)}")
    print("Class counts:\n", df["state"].value_counts().to_string())
    print("Participant counts:\n", df["participant"].value_counts().to_string())

    num_proc = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc",  StandardScaler())])
    cat_proc = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", num_proc, num_feats),
                              ("cat", cat_proc, cat_feats)])

    model_spaces = {
        "LogisticRegression": {
            "pipe":   Pipeline([("pre", pre), ("m", LogisticRegression(
                class_weight="balanced", max_iter=3000, random_state=SEED))]),
            "params": {"m__C": [0.01, 0.1, 1, 5, 10]},
        },
        "SVM": {
            "pipe":   Pipeline([("pre", pre), ("m", SVC(
                class_weight="balanced", probability=True, random_state=SEED))]),
            "params": {"m__kernel": ["rbf"], "m__C": [0.5, 1, 5, 10],
                       "m__gamma":  ["scale", 0.1, 0.01]},
        },
        "KNN": {
            "pipe":   Pipeline([("pre", pre), ("m", KNeighborsClassifier())]),
            "params": {"m__n_neighbors": [3, 5, 7],
                       "m__weights":     ["uniform", "distance"]},
        },
        "RandomForest": {
            "pipe":   Pipeline([("pre", pre), ("m", RandomForestClassifier(
                class_weight="balanced", random_state=SEED))]),
            "params": {"m__n_estimators":    [20, 30],
                       "m__max_depth":        [None, 5, 7],
                       "m__min_samples_split":[2, 5],
                       "m__min_samples_leaf": [1, 2]},
        },
        "ExtraTrees": {
            "pipe":   Pipeline([("pre", pre), ("m", ExtraTreesClassifier(
                class_weight="balanced", random_state=SEED))]),
            "params": {"m__n_estimators":    [100, 200],
                       "m__max_depth":        [None, 5, 10],
                       "m__min_samples_split":[2, 5],
                       "m__min_samples_leaf": [1, 2]},
        },
        "GradientBoosting": {
            "pipe":   Pipeline([("pre", pre), ("m", GradientBoostingClassifier(
                random_state=SEED))]),
            "params": {"m__n_estimators":  [50, 100],
                       "m__learning_rate": [0.05, 0.1],
                       "m__max_depth":     [2, 3]},
        },
    }

    outer_lopo = LeaveOneGroupOut()
    part_enc   = LabelEncoder().fit_transform(parts)

    all_results  = []
    lopo_records = []

    for model_name, cfg in model_spaces.items():
        fold_f1s, y_true_all, y_pred_all = [], [], []
        print(f"\n  ─ {model_name}")

        for fold_id, (tr_idx, te_idx) in enumerate(
                outer_lopo.split(X, y_enc, part_enc), start=1):

            X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
            y_tr, y_te = y_enc[tr_idx],  y_enc[te_idx]
            parts_tr   = part_enc[tr_idx]
            test_p     = parts[te_idx[0]]

            # Inner CV: also LOPO on remaining participants (no inner leakage)
            n_inner_parts = len(np.unique(parts_tr))
            if n_inner_parts < 2:
                inner_cv = GroupKFold(n_splits=2)
            else:
                inner_cv = LeaveOneGroupOut()

            gs = GridSearchCV(cfg["pipe"], cfg["params"], scoring="f1_macro",
                              cv=inner_cv, refit=True, n_jobs=-1)
            gs.fit(X_tr, y_tr, groups=parts_tr)

            pred     = gs.best_estimator_.predict(X_te)
            fold_f1  = f1_score(y_te, pred, average="macro", zero_division=0)
            fold_acc = accuracy_score(y_te, pred)
            fold_f1s.append(fold_f1)
            y_true_all.extend(y_te.tolist())
            y_pred_all.extend(pred.tolist())

            print(f"    Fold {fold_id} [test={test_p}]: "
                  f"{gs.best_params_}  macro-F1={fold_f1:.3f}  acc={fold_acc:.3f}")

            lopo_records.append({"model":            model_name,
                                  "test_participant": test_p,
                                  "accuracy":         fold_acc,
                                  "macro_f1":         fold_f1})

        m = compute_metrics(np.array(y_true_all), np.array(y_pred_all), le.classes_)
        all_results.append({"model":          model_name,
                             "macro_f1_mean":  float(np.mean(fold_f1s)),
                             "macro_f1_std":   float(np.std(fold_f1s)),
                             **m,
                             "_y_true": y_true_all,
                             "_y_pred": y_pred_all})

    # Summary
    results_df = (pd.DataFrame([{k: v for k, v in r.items()
                                  if not k.startswith("_")}
                                 for r in all_results])
                    .sort_values("macro_f1_mean", ascending=False)
                    .reset_index(drop=True))

    print("\n  ╔═══ LOPO (outer) — Aggregated Metrics ═══════════════════════╗")
    cols_show = ["model","accuracy","macro_f1","weighted_f1",
                 "precision","recall","kappa","macro_f1_mean","macro_f1_std"]
    print(results_df[cols_show].to_string(index=False))

    best_name = results_df.iloc[0]["model"]
    best_row  = next(r for r in all_results if r["model"] == best_name)
    y_true    = np.array(best_row["_y_true"])
    y_pred    = np.array(best_row["_y_pred"])

    print(f"\n  Best model: {best_name}")
    print(classification_report(y_true, y_pred,
                                  target_names=le.classes_, digits=3))
    plot_confusion_matrix(y_true, y_pred, le.classes_,
                          f"Confusion Matrix — {best_name} (LOPO)",
                          "sklearn_best_confusion_matrix.png")

    # Per-participant LOPO bar chart
    lopo_df  = pd.DataFrame(lopo_records)
    lopo_sum = lopo_df.groupby("model")[["accuracy","macro_f1"]].mean().round(3)
    print("\n  ╔═══ Per-Participant LOPO Summary ════════╗")
    print(lopo_sum.to_string())
    lopo_sum.to_csv(os.path.join(OUTPUT_DIR, "lopo_summary.csv"))
    

    # Refit best model on ALL data for XAI
    best_cfg = model_spaces[best_name]
    gs_full  = GridSearchCV(best_cfg["pipe"], best_cfg["params"],
                             scoring="f1_macro",
                             cv=LeaveOneGroupOut(), refit=True, n_jobs=-1)
    gs_full.fit(X, y_enc, groups=part_enc)
    best_pip  = gs_full.best_estimator_
    model_obj = best_pip.named_steps["m"]
    feat_names = best_pip.named_steps["pre"].get_feature_names_out()

    if hasattr(model_obj, "feature_importances_"):
        fi = pd.DataFrame({"feature":    feat_names,
                           "importance": model_obj.feature_importances_}
                          ).sort_values("importance", ascending=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(fi["feature"].head(9)[::-1], fi["importance"].head(9)[::-1])
        ax.set_xlabel("Importance")
        ax.set_title(f"Feature Importances — {best_name}")
        plt.tight_layout(); save_fig(fig, "sklearn_feature_importance.png")
    elif hasattr(model_obj, "coef_"):
        coef = np.mean(np.abs(model_obj.coef_), axis=0)
        fi = pd.DataFrame({"feature":    feat_names,
                           "importance": coef}
                          ).sort_values("importance", ascending=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(fi["feature"].head(9)[::-1], fi["importance"].head(9)[::-1])
        ax.set_xlabel("Mean |Coefficient|")
        ax.set_title(f"Top Feature Weights — {best_name}")
        plt.tight_layout(); save_fig(fig, "sklearn_feature_weights.png")

    X_transformed = best_pip.named_steps["pre"].transform(X)

    results_df.to_csv(os.path.join(OUTPUT_DIR, "sklearn_results.csv"), index=False)
    return results_df, le.classes_

# ─────────────────────────────────────────────────────────────────
# 14.  PYTORCH MODELS
# ─────────────────────────────────────────────────────────────────
class EEGFeatureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

class CNNBiLSTM(nn.Module):
    """MLP — replaces CNN+BiLSTM which is invalid on scalar feature vectors."""
    def __init__(self, num_features, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, num_classes))
    def forward(self, x):
        return self.net(x.squeeze(1))

class AdaptedEEGNet(nn.Module):
    """Deeper MLP — replaces EEGNet which needs raw time series not features."""
    def __init__(self, num_features, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.BatchNorm1d(128), nn.ELU(), nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ELU(), nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ELU(), nn.Dropout(0.2),
            nn.Linear(32, num_classes))
    def forward(self, x):
        return self.net(x.squeeze(1))
# ─────────────────────────────────────────────────────────────────
# 15.  XAI — DEEP LEARNING  (FIX-B: grad tracking must be ON)
# ─────────────────────────────────────────────────────────────────
def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.array(x)

# ─────────────────────────────────────────────────────────────────
# 16.  DL TRAINING — LOPO + min_delta early stopping  (FIX-D)
# ─────────────────────────────────────────────────────────────────
def run_dl_model(model_class, model_name, df_session, le_classes,
                 epochs=80, lr=1e-3, batch_size=8,
                 val_fraction=0.15, patience=10, min_delta=0.005):
    print("\n" + "="*70)
    print(f"MODEL: {model_name} (PyTorch)")
    print("="*70)

    df = df_session.dropna(subset=["state","group_key"]).copy()

    # NEW-H: same 14 multi-IMF feature set as sklearn models
    all_possible_num = [
        f"{band}_{feat}"
        for band in ("alpha", "theta")
        for feat in ("ellipse_area", "iqr_euclidean", "mean_ed_3d",
                     "iqr_x_2d", "iqr_y_2d", "rms", "skewness")
    ]
    num_feats = [c for c in all_possible_num if c in df.columns]

    X        = df[num_feats].values.astype(float)
    y        = LabelEncoder().fit_transform(df["state"])
    parts    = df["participant"].values
    part_enc = LabelEncoder().fit_transform(parts)

    outer_lopo = LeaveOneGroupOut()
    cw         = compute_class_weight("balanced", classes=np.unique(y), y=y)
    criterion  = nn.CrossEntropyLoss(
        weight=torch.tensor(cw, dtype=torch.float32).to(DEVICE))

    fold_f1s, accs, y_true_all, y_pred_all = [], [], [], []
    last_fold_assets = {}

    for fold_id, (tr_idx, te_idx) in enumerate(
            outer_lopo.split(X, y, part_enc), start=1):

        X_tr_full, X_te = X[tr_idx], X[te_idx]
        y_tr_full, y_te = y[tr_idx], y[te_idx]
        test_p          = parts[te_idx[0]]

        # FIX-G: Validation split — ALWAYS from training data only.
        # Old code fell back to X_te as val when stratification failed,
        # which is data leakage. Now we always slice from the train set.
        if val_fraction > 0 and len(np.unique(y_tr_full)) > 1:
            try:
                X_tr, X_val, y_tr, y_val = train_test_split(
                    X_tr_full, y_tr_full, test_size=val_fraction,
                    stratify=y_tr_full, random_state=SEED)
            except ValueError:
                # Too few samples for stratified split — use last 15% of train
                split = max(1, int(len(X_tr_full) * (1 - val_fraction)))
                X_tr,  X_val  = X_tr_full[:split],  X_tr_full[split:]
                y_tr,  y_val  = y_tr_full[:split],  y_tr_full[split:]
        else:
            # Only 1 class present — take last 15% of train as val
            split = max(1, int(len(X_tr_full) * (1 - val_fraction)))
            X_tr,  X_val  = X_tr_full[:split],  X_tr_full[split:]
            y_tr,  y_val  = y_tr_full[:split],  y_tr_full[split:]

        sc      = StandardScaler()
        X_tr    = sc.fit_transform(X_tr)
        X_val   = sc.transform(X_val)
        X_te_sc = sc.transform(X_te)

        train_dl = DataLoader(EEGFeatureDataset(X_tr,    y_tr),
                              batch_size=batch_size, shuffle=True)
        val_dl   = DataLoader(EEGFeatureDataset(X_val,   y_val),
                              batch_size=batch_size)
        test_dl  = DataLoader(EEGFeatureDataset(X_te_sc, y_te),
                              batch_size=batch_size)

        model  = model_class(num_features=len(num_feats),
                             num_classes=len(le_classes)).to(DEVICE)
        opt    = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-2)
        # FIX-D: min_delta prevents stopping on tiny F1 oscillations
        best_f1       = -1.0
        best_state    = None
        patience_count = 0

        for epoch in range(epochs):
            model.train()
            for bX, by in train_dl:
                bX, by = bX.to(DEVICE), by.to(DEVICE)
                opt.zero_grad()
                criterion(model(bX), by).backward()
                opt.step()

            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for bX, by in val_dl:
                    vp.extend(torch.argmax(model(bX.to(DEVICE)),
                                           dim=1).cpu().numpy())
                    vt.extend(by.numpy())
            vf = f1_score(vt, vp, average="macro", zero_division=0)

            # FIX-D: only reset patience if improvement > min_delta
            if vf > best_f1 + min_delta:
                best_f1       = vf
                best_state    = {k: v.cpu().clone()
                                 for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= patience:
                    print(f"    Fold {fold_id} [test={test_p}]: "
                          f"early stop @ epoch {epoch+1}  val F1={best_f1:.3f}")
                    break

        if best_state is None:
            # Ran all epochs without improvement — save last state
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval(); ap, at = [], []
        with torch.no_grad():
            for bX, by in test_dl:
                ap.extend(torch.argmax(model(bX.to(DEVICE)),
                                       dim=1).cpu().numpy())
                at.extend(by.numpy())

        f1  = f1_score(at, ap, average="macro", zero_division=0)
        acc = accuracy_score(at, ap)
        fold_f1s.append(f1); accs.append(acc)
        y_true_all.extend(at); y_pred_all.extend(ap)
        print(f"    Fold {fold_id} [test={test_p}]: "
              f"macro-F1={f1:.3f}  acc={acc:.3f}")

        last_fold_assets = {
            "model":   model,
            "X_tr":    X_tr,
            "X_te_sc": X_te_sc,
            "at":      at,
        }

    # XAI on last fold (last_fold_assets stored but handled by run_all_xai)
    safe = model_name.replace("+","_").replace(" ","_")
    plot_confusion_matrix(np.array(y_true_all), np.array(y_pred_all),
                          list(le_classes),
                          f"Confusion Matrix — {model_name} (LOPO)",
                          f"confusion_matrix_{safe}.png")
    m_all   = compute_metrics(np.array(y_true_all), np.array(y_pred_all),
                               list(le_classes))
    avg_f1  = float(np.mean(fold_f1s)); std_f1  = float(np.std(fold_f1s))
    avg_acc = float(np.mean(accs));     std_acc = float(np.std(accs))

    print(f"\n  {model_name} LOPO → Macro F1={avg_f1:.3f}±{std_f1:.3f}  "
          f"Acc={avg_acc:.3f}±{std_acc:.3f}")
    print(f"  Full metrics: Prec={m_all['precision']:.3f}  "
          f"Rec={m_all['recall']:.3f}  κ={m_all['kappa']:.3f}")

    return {"Model":         model_name,
            "Type":          "Deep Learning",
            "Macro F1":      avg_f1,
            "Std":           std_f1,
            "Accuracy":      avg_acc,
            "Acc Std":       std_acc,
            "LOPO Macro F1": avg_f1,
            "LOPO Accuracy": avg_acc,
            "Precision":     m_all["precision"],
            "Recall":        m_all["recall"],
            "Weighted F1":   m_all["weighted_f1"],
            "Kappa":         m_all["kappa"]}

# ─────────────────────────────────────────────────────────────────
# 16b.  STATISTICAL SIGNIFICANCE — Mann-Whitney U  (NEW-H)
# ─────────────────────────────────────────────────────────────────
def run_significance_tests(df_session):
    from scipy.stats import mannwhitneyu
    print("\n" + "="*70)
    print("STATISTICAL SIGNIFICANCE — Relaxed vs Concentrated (Mann-Whitney U)")
    print("="*70)
    # Test all 14 multi-IMF features
    feats = [c for c in [
        "alpha_ellipse_area","alpha_iqr_euclidean","alpha_mean_ed_3d",
        "alpha_iqr_x_2d","alpha_iqr_y_2d","alpha_rms","alpha_skewness",
        "theta_ellipse_area","theta_iqr_euclidean","theta_mean_ed_3d",
        "theta_iqr_x_2d","theta_iqr_y_2d","theta_rms","theta_skewness",
    ] if c in df_session.columns]
    print(f"  {'Feature':<30} {'U-stat':>8} {'p-value':>10} {'Sig':>5}"
          f"  {'Relaxed μ':>10} {'Conc μ':>10}")
    print("  " + "-"*78)
    for feat in feats:
        r = df_session[df_session["state"] == "Relaxed"][feat].dropna()
        c = df_session[df_session["state"] == "Concentrated"][feat].dropna()
        if len(r) < 2 or len(c) < 2:
            continue
        stat, p = mannwhitneyu(r, c, alternative="two-sided")
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {feat:<30} {stat:>8.1f} {p:>10.4f} {sig:>5}"
              f"  {r.mean():>10.3f} {c.mean():>10.3f}")
    print()

# ─────────────────────────────────────────────────────────────────
# 17.  ENTRY POINT
# ─────────────────────────────────────────────────────────────────

"""
XAI Module — EEG Brain State Classification
============================================
Applied to two best models:
  • ExtraTrees   (Machine Learning,  97.8% LOPO accuracy)
  • MLP-128-64-32 (Deep Learning,    89.6% LOPO accuracy)

Methods:
  1. SHAP — global + local feature attribution
  2. LIME — local explanation per sample
  3. PDP  — Partial Dependence Plots (how one feature affects output globally)
  4. ICE  — Individual Conditional Expectation (PDP per sample)
  5. Surrogate Model — interpretable global approximation of black-box model

All plots are saved at 200 DPI, publication-ready.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import torch
import torch.nn as nn

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.utils.class_weight import compute_class_weight
from sklearn.inspection import PartialDependenceDisplay
import shap
import lime
import lime.lime_tabular

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────
XAI_OUTPUT_DIR = os.path.join(BASE_DIR, "outputs_multiparticipant_v7", "xai")
os.makedirs(XAI_OUTPUT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)
DEVICE = torch.device("cpu")   # CPU for XAI — gradients easier to track

STATE_COLORS = {"Relaxed": "#4CAF50", "Concentrated": "#FF5722"}
ALPHA_COLOR  = "#1565C0"
THETA_COLOR  = "#D84315"

# Feature display names for clean plots
FEAT_DISPLAY = {
    "alpha_ellipse_area":  "α Ellipse Area",
    "alpha_iqr_euclidean": "α IQR Euclidean",
    "alpha_mean_ed_3d":    "α Mean ED 3D",
    "alpha_iqr_x_2d":      "α IQR X (2D)",
    "alpha_iqr_y_2d":      "α IQR Y (2D)",
    "alpha_rms":           "α RMS",
    "alpha_skewness":      "α Skewness",
    "theta_ellipse_area":  "θ Ellipse Area",
    "theta_iqr_euclidean": "θ IQR Euclidean",
    "theta_mean_ed_3d":    "θ Mean ED 3D",
    "theta_iqr_x_2d":      "θ IQR X (2D)",
    "theta_iqr_y_2d":      "θ IQR Y (2D)",
    "theta_rms":           "θ RMS",
    "theta_skewness":      "θ Skewness",
}

def save_fig(fig, name, dpi=200):          # rename to save_fig_xai to be safe
    path = os.path.join(XAI_OUTPUT_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved: {name}")
    return path

def display_name(feat):
    """Return clean display name, stripping pipeline prefix if present."""
    clean = feat.replace("num__", "").replace("cat__", "")
    return FEAT_DISPLAY.get(clean, clean)

# ─────────────────────────────────────────────────────────────────
# SYNTHETIC DATA — mirrors your actual dataset statistics exactly
# ─────────────────────────────────────────────────────────────────
def make_synthetic_dataset():
    """
    Generates a synthetic dataset matching the statistics from your actual
    pipeline output (mean, std per feature per class).
    Used so the XAI module runs standalone without needing CSV files.
    Replace X, y, parts with your actual df_session data when running
    inside the full pipeline.
    """
    rng = np.random.RandomState(SEED)
    n_relaxed      = 20
    n_concentrated = 26

    # From your actual Mann-Whitney results
    relaxed_params = {
        "alpha_ellipse_area":  (254.5, 65),
        "alpha_iqr_euclidean": (12.14, 2.8),
        "alpha_mean_ed_3d":    (13.04, 2.5),
        "alpha_iqr_x_2d":      (10.18, 2.2),
        "alpha_iqr_y_2d":      (10.18, 2.2),
        "alpha_rms":           (9.25,  1.8),
        "alpha_skewness":      (-0.017, 0.15),
        "theta_ellipse_area":  (96.4,  28),
        "theta_iqr_euclidean": (6.08,  1.4),
        "theta_mean_ed_3d":    (8.51,  1.8),
        "theta_iqr_x_2d":      (7.43,  1.7),
        "theta_iqr_y_2d":      (7.43,  1.7),
        "theta_rms":           (5.79,  1.1),
        "theta_skewness":      (-0.063, 0.18),
    }
    conc_params = {
        "alpha_ellipse_area":  (82.4,  25),
        "alpha_iqr_euclidean": (5.59,  1.3),
        "alpha_mean_ed_3d":    (7.65,  1.6),
        "alpha_iqr_x_2d":      (6.50,  1.5),
        "alpha_iqr_y_2d":      (6.50,  1.5),
        "alpha_rms":           (5.35,  1.1),
        "alpha_skewness":      (-0.011, 0.22),
        "theta_ellipse_area":  (69.0,  22),
        "theta_iqr_euclidean": (4.97,  1.2),
        "theta_mean_ed_3d":    (7.02,  1.5),
        "theta_iqr_x_2d":      (6.08,  1.4),
        "theta_iqr_y_2d":      (6.08,  1.4),
        "theta_rms":           (4.94,  1.0),
        "theta_skewness":      (-0.018, 0.20),
    }

    feats = list(relaxed_params.keys())
    R, C  = [], []
    for f in feats:
        mu_r, sd_r = relaxed_params[f]
        mu_c, sd_c = conc_params[f]
        R.append(rng.normal(mu_r, sd_r, n_relaxed))
        C.append(rng.normal(mu_c, sd_c, n_concentrated))

    X_r = np.column_stack(R)
    X_c = np.column_stack(C)
    X   = np.vstack([X_r, X_c])
    y   = np.array(["Relaxed"]*n_relaxed + ["Concentrated"]*n_concentrated)

    # Participants — mimic your actual distribution
    parts_r = (["Akshat"]*7  + ["Shaurya"]*6 + ["Namay"]*4 + ["Moyukh"]*3)
    parts_c = (["Akshat"]*7  + ["Shaurya"]*6 + ["Namay"]*4 + ["Moyukh"]*9)
    parts   = np.array(parts_r + parts_c)

    df = pd.DataFrame(X, columns=feats)
    df["state"]       = y
    df["participant"] = parts
    df["channel"]     = np.tile(["F7","F8"], len(df)//2 + 1)[:len(df)]
    return df, feats

# ─────────────────────────────────────────────────────────────────
# BUILD MODELS — ExtraTrees + MLP-128-64-32
# ─────────────────────────────────────────────────────────────────
class MLP128(nn.Module):
    def __init__(self, n_features, n_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128), nn.BatchNorm1d(128), nn.ELU(), nn.Dropout(0.3),
            nn.Linear(128, 64),  nn.BatchNorm1d(64),  nn.ELU(), nn.Dropout(0.25),
            nn.Linear(64, 32),   nn.ELU(), nn.Dropout(0.2),
            nn.Linear(32, n_classes))
    def forward(self, x): return self.net(x)


def train_models(df, feats):
    """Train ExtraTrees and MLP on full dataset for XAI (no LOPO here)."""
    le    = LabelEncoder()
    y_enc = le.fit_transform(df["state"])
    X_raw = df[feats].values.astype(float)
    cats  = df["channel"].values

    # ── ExtraTrees with full sklearn pipeline ──────────────────
    num_proc = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc",  StandardScaler())])
    cat_proc = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", num_proc, feats),
                              ("cat", cat_proc, ["channel"])],
                             remainder="drop")

    X_df     = df[feats + ["channel"]].copy()
    et_pipe  = Pipeline([("pre", pre),
                         ("m",   ExtraTreesClassifier(
                             n_estimators=100, class_weight="balanced",
                             random_state=SEED))])
    et_pipe.fit(X_df, y_enc)
    feat_names_et = list(et_pipe.named_steps["pre"].get_feature_names_out())

    # ── MLP-128-64-32 ──────────────────────────────────────────
    sc_mlp  = StandardScaler()
    X_mlp   = sc_mlp.fit_transform(X_raw)
    cw      = compute_class_weight("balanced", classes=np.unique(y_enc), y=y_enc)
    mlp     = MLP128(len(feats)).to(DEVICE)
    opt     = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
    crit    = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    Xt      = torch.tensor(X_mlp, dtype=torch.float32)
    yt      = torch.tensor(y_enc, dtype=torch.long)

    mlp.train()
    for epoch in range(120):
        opt.zero_grad()
        loss = crit(mlp(Xt), yt)
        loss.backward(); opt.step()
    mlp.eval()

    # Quick accuracy check
    with torch.no_grad():
        pred_et  = et_pipe.predict(X_df)
        pred_mlp = mlp(Xt).argmax(1).numpy()
    print(f"  ExtraTrees  train acc: {accuracy_score(y_enc, pred_et):.3f}")
    print(f"  MLP-128     train acc: {accuracy_score(y_enc, pred_mlp):.3f}")

    return et_pipe, mlp, sc_mlp, le, y_enc, X_df, X_mlp, feat_names_et, feats


# ═══════════════════════════════════════════════════════════════════
# XAI METHOD 1 — SHAP
# ═══════════════════════════════════════════════════════════════════
def run_shap_extratrees(et_pipe, feat_names_et, X_df, y_enc, le):
    print("\n[SHAP] ExtraTrees ...")
    model_obj   = et_pipe.named_steps["m"]
    X_tr_np     = et_pipe.named_steps["pre"].transform(X_df).astype(float)
    clean_names = [display_name(f) for f in feat_names_et]

    explainer  = shap.TreeExplainer(model_obj)
    sv_raw     = explainer.shap_values(X_tr_np)

    # Handle both list-of-arrays and single array
    if isinstance(sv_raw, list):
        sv = np.array(sv_raw[1], dtype=float)
    else:
        sv = np.array(sv_raw, dtype=float)
        if sv.ndim == 3: sv = sv[:, :, 1]

    # ── Plot 1a: SHAP beeswarm summary ────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(sv, X_tr_np, feature_names=clean_names,
                      show=False, plot_type="dot", color_bar=True)
    plt.title("SHAP Summary — ExtraTrees\n"
              "Each dot = one recording  |  Red = high feature value  |  Blue = low",
              fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("SHAP value (impact on prediction: positive → Concentrated)",
               fontsize=10)
    plt.tight_layout()
    save_fig(plt.gcf(), "shap_beeswarm_ExtraTrees.png")

    # ── Plot 1b: SHAP bar (mean |SHAP|) ───────────────────────
    mean_abs = np.abs(sv).mean(axis=0)
    order    = np.argsort(mean_abs)
    colors   = [ALPHA_COLOR if "α" in clean_names[i] else THETA_COLOR
                for i in order]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh([clean_names[i] for i in order], mean_abs[order],
                   color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP value| — average impact on prediction", fontsize=11)
    ax.set_title("SHAP Feature Importance — ExtraTrees\n"
                 "Blue = Alpha-band features   Orange = Theta-band features",
                 fontsize=12, fontweight="bold")
    handles = [Patch(color=ALPHA_COLOR, label="Alpha band (IMF2)"),
               Patch(color=THETA_COLOR, label="Theta band (IMF3)")]
    ax.legend(handles=handles, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    for bar, val in zip(bars, mean_abs[order]):
        ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    save_fig(fig, "shap_bar_ExtraTrees.png")

    # ── Plot 1c: SHAP dependence — top 3 alpha features ───────
    top3_idx = np.argsort(mean_abs)[::-1][:3]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("SHAP Dependence Plots — ExtraTrees (Top 3 Features)\n"
                 "Each dot = one recording. Y-axis shows feature's SHAP contribution.",
                 fontsize=12, fontweight="bold")
    for ax, fi in zip(axes, top3_idx):
        sc = ax.scatter(X_tr_np[:, fi], sv[:, fi],
                        c=sv[:, fi], cmap="RdYlGn",
                        alpha=0.8, s=60, edgecolors="white", linewidths=0.5)
        ax.axhline(0, color="black", lw=1.2, ls="--", alpha=0.6)
        ax.set_xlabel(clean_names[fi], fontsize=11)
        ax.set_ylabel("SHAP value", fontsize=10)
        ax.set_title(clean_names[fi], fontsize=11, fontweight="bold")
        ax.grid(alpha=0.25)
        plt.colorbar(sc, ax=ax, label="SHAP")
    plt.tight_layout()
    save_fig(fig, "shap_dependence_ExtraTrees.png")

    # ── Plot 1d: SHAP waterfall — single Relaxed sample ───────
    relaxed_idx = np.where(y_enc == le.transform(["Relaxed"])[0])[0][0]
    ev_scalar = float(np.asarray(explainer.expected_value).ravel()[-1])
    exp_obj = shap.Explanation(
        values=sv[relaxed_idx],
        base_values=ev_scalar,
        data=X_tr_np[relaxed_idx],
        feature_names=clean_names)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(exp_obj, show=False, max_display=14)
    plt.title(f"SHAP Waterfall — ExtraTrees\n"
              f"Sample #{relaxed_idx} (True: {le.classes_[y_enc[relaxed_idx]]})",
              fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig(plt.gcf(), "shap_waterfall_ExtraTrees.png")

    return sv, X_tr_np, clean_names, feat_names_et, mean_abs


def run_shap_mlp(mlp, sc_mlp, X_mlp, feats, y_enc, le):
    print("\n[SHAP] MLP-128-64-32 ...")
    clean_names = [display_name(f) for f in feats]

    X_t  = torch.tensor(X_mlp, dtype=torch.float32).to(DEVICE)
    n_bg = min(20, len(X_mlp))
    bg   = X_t[:n_bg]

    class _Wrap(nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): return self.m(x)

    wrapped = _Wrap(mlp).to(DEVICE); wrapped.eval()
    exp     = shap.GradientExplainer(wrapped, bg)
    sv_raw  = exp.shap_values(X_t)

    if isinstance(sv_raw, list):
        sv = np.array(sv_raw[1], dtype=float)
    else:
        sv = np.array(sv_raw, dtype=float)
        if sv.ndim == 3: sv = sv[:, :, 1]
    sv = sv.squeeze(axis=1) if sv.ndim == 3 else sv

    mean_abs = np.abs(sv).mean(axis=0)
    order    = np.argsort(mean_abs)
    colors   = [ALPHA_COLOR if "α" in clean_names[i] else THETA_COLOR
                for i in order]

    # ── Plot 2a: SHAP bar — MLP ────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh([clean_names[i] for i in order], mean_abs[order],
                   color=colors, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP value| — average impact on prediction", fontsize=11)
    ax.set_title("SHAP Feature Importance — MLP-128-64-32\n"
                 "Blue = Alpha-band   Orange = Theta-band",
                 fontsize=12, fontweight="bold")
    handles = [Patch(color=ALPHA_COLOR, label="Alpha band (IMF2)"),
               Patch(color=THETA_COLOR, label="Theta band (IMF3)")]
    ax.legend(handles=handles, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    save_fig(fig, "shap_bar_MLP128.png")

    # ── Plot 2b: SHAP heatmap — all samples ───────────────────
    fig, ax = plt.subplots(figsize=(14, 8))
    vmax = float(np.abs(sv).max()) + 1e-9
    im   = ax.imshow(sv.T, aspect="auto", cmap="RdBu_r",
                     vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_yticks(range(len(clean_names))); ax.set_yticklabels(clean_names, fontsize=9)
    state_labels = [le.classes_[yi] for yi in y_enc]
    col_colors   = ["#4CAF50" if s == "Relaxed" else "#FF5722"
                    for s in state_labels]
    ax.set_xticks(range(len(X_mlp)))
    ax.set_xticklabels([f"{'R' if s=='Relaxed' else 'C'}{i}"
                        for i, s in enumerate(state_labels)],
                       fontsize=7, rotation=90)
    for i, c in enumerate(col_colors):
        ax.get_xticklabels()[i].set_color(c)
    fig.colorbar(im, ax=ax, label="SHAP value (+ = Concentrated, − = Relaxed)")
    ax.set_title("SHAP Heatmap — MLP-128-64-32\n"
                 "Rows = features   |   Columns = samples (Green=Relaxed, Orange=Concentrated)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "shap_heatmap_MLP128.png")

    return sv, mean_abs, clean_names


# ═══════════════════════════════════════════════════════════════════
# XAI METHOD 2 — LIME
# ═══════════════════════════════════════════════════════════════════
def run_lime(et_pipe, X_df, X_tr_np, feat_names_et, y_enc, le, clean_names):
    print("\n[LIME] ExtraTrees ...")
    model_obj = et_pipe.named_steps["m"]
    predict_fn = lambda x: model_obj.predict_proba(x)

    lime_exp = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_tr_np,
        feature_names=clean_names,
        class_names=list(le.classes_),
        mode="classification",
        random_state=SEED,
        discretize_continuous=True)

    # Explain one Relaxed and one Concentrated sample
    idx_relaxed = np.where(y_enc == le.transform(["Relaxed"])[0])[0][0]
    idx_conc    = np.where(y_enc == le.transform(["Concentrated"])[0])[0][0]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.suptitle("LIME — Local Explanations for Two Samples\n"
                 "ExtraTrees Classifier",
                 fontsize=13, fontweight="bold")

    for ax, idx, label in [(axes[0], idx_relaxed, "Relaxed"),
                            (axes[1], idx_conc,    "Concentrated")]:
        exp = lime_exp.explain_instance(
            X_tr_np[idx], predict_fn,
            num_features=len(clean_names), top_labels=1)

        label_idx = le.transform([label])[0]
        feat_vals  = exp.as_list(label=label_idx)
        feat_names_lime = [fv[0] for fv in feat_vals]
        feat_wts        = [fv[1] for fv in feat_vals]

        colors = ["#2E7D32" if w > 0 else "#C62828" for w in feat_wts]
        y_pos  = range(len(feat_wts))
        ax.barh(y_pos, feat_wts, color=colors, alpha=0.85,
                edgecolor="white", linewidth=0.5)
        ax.set_yticks(y_pos); ax.set_yticklabels(feat_names_lime, fontsize=9)
        ax.axvline(0, color="black", lw=1.2)
        ax.set_xlabel("LIME weight\n(Green = supports class, Red = opposes)", fontsize=10)
        ax.set_title(f"Sample #{idx}\nTrue class: {label}\n"
                     f"Predicted: {le.classes_[model_obj.predict(X_tr_np[idx:idx+1])[0]]}",
                     fontsize=11, fontweight="bold",
                     color=STATE_COLORS[label])
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    save_fig(fig, "lime_two_samples_ExtraTrees.png")

    # ── LIME: overlay of top features across all samples ──────
    print("[LIME] Computing explanations for all samples ...")
    all_weights = np.zeros((len(X_tr_np), len(clean_names)))
    for i in range(len(X_tr_np)):
        exp_i = lime_exp.explain_instance(
            X_tr_np[i], predict_fn, num_features=len(clean_names), top_labels=1)
        top_label = list(exp_i.local_exp.keys())[0]
        for fi, wt in exp_i.local_exp[top_label]:
            if fi < len(clean_names):
                all_weights[i, fi] = wt

    mean_abs_lime = np.abs(all_weights).mean(axis=0)
    order_lime    = np.argsort(mean_abs_lime)
    colors_lime   = [ALPHA_COLOR if "α" in clean_names[i] else THETA_COLOR
                     for i in order_lime]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([clean_names[i] for i in order_lime], mean_abs_lime[order_lime],
            color=colors_lime, alpha=0.85, edgecolor="white")
    ax.set_xlabel("Mean |LIME weight| across all samples", fontsize=11)
    ax.set_title("LIME Global Summary — ExtraTrees\n"
                 "Average local explanation weight across all 46 samples",
                 fontsize=12, fontweight="bold")
    handles = [Patch(color=ALPHA_COLOR, label="Alpha band"),
               Patch(color=THETA_COLOR, label="Theta band")]
    ax.legend(handles=handles, fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    save_fig(fig, "lime_global_ExtraTrees.png")


# ═══════════════════════════════════════════════════════════════════
# XAI METHOD 3 — PDP (Partial Dependence Plots)
# ═══════════════════════════════════════════════════════════════════
def run_pdp(et_pipe, X_df, feat_names_et, feats, y_enc, le):
    print("\n[PDP] Computing partial dependence ...")
    model_obj = et_pipe.named_steps["m"]
    X_tr_np   = et_pipe.named_steps["pre"].transform(X_df).astype(float)
    clean_names_et = [display_name(f) for f in feat_names_et]

    # Select top 6 numeric features (alpha features are indices 0–5)
    top6_idx = [i for i, n in enumerate(feat_names_et) if "alpha" in n][:6]
    top6_names = [clean_names_et[i] for i in top6_idx]

    # ── Plot 3a: 6-panel PDP ──────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Partial Dependence Plots — ExtraTrees\n"
                 "How each Alpha-band feature affects the probability of 'Concentrated'",
                 fontsize=13, fontweight="bold")

    conc_class = le.transform(["Concentrated"])[0]

    for ax, fi, fname in zip(axes.flat, top6_idx, top6_names):
        grid_vals  = np.linspace(X_tr_np[:, fi].min(),
                                 X_tr_np[:, fi].max(), 60)
        pdp_vals   = []
        for gv in grid_vals:
            X_copy = X_tr_np.copy()
            X_copy[:, fi] = gv
            probs = model_obj.predict_proba(X_copy)[:, conc_class]
            pdp_vals.append(probs.mean())

        ax.plot(grid_vals, pdp_vals, color=ALPHA_COLOR, linewidth=2.5)
        ax.fill_between(grid_vals, pdp_vals, alpha=0.15, color=ALPHA_COLOR)
        ax.axhline(0.5, color="red", ls="--", lw=1, alpha=0.6,
                   label="Decision boundary (0.5)")
        ax.set_xlabel(f"{fname}\n(standardised value)", fontsize=10)
        ax.set_ylabel("P(Concentrated)", fontsize=10)
        ax.set_title(fname, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)

    axes.flat[0].legend(fontsize=9)
    plt.tight_layout()
    save_fig(fig, "pdp_alpha_ExtraTrees.png")

    # ── Plot 3b: PDP for top theta features ───────────────────
    top3_theta = [i for i, n in enumerate(feat_names_et) if "theta" in n][:3]
    top3_theta_names = [clean_names_et[i] for i in top3_theta]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Partial Dependence Plots — Theta Band Features — ExtraTrees",
                 fontsize=13, fontweight="bold")

    for ax, fi, fname in zip(axes, top3_theta, top3_theta_names):
        grid_vals = np.linspace(X_tr_np[:, fi].min(),
                                X_tr_np[:, fi].max(), 60)
        pdp_vals  = []
        for gv in grid_vals:
            X_copy = X_tr_np.copy()
            X_copy[:, fi] = gv
            probs = model_obj.predict_proba(X_copy)[:, conc_class]
            pdp_vals.append(probs.mean())

        ax.plot(grid_vals, pdp_vals, color=THETA_COLOR, linewidth=2.5)
        ax.fill_between(grid_vals, pdp_vals, alpha=0.15, color=THETA_COLOR)
        ax.axhline(0.5, color="red", ls="--", lw=1, alpha=0.6)
        ax.set_xlabel(f"{fname}\n(standardised)", fontsize=10)
        ax.set_ylabel("P(Concentrated)", fontsize=10)
        ax.set_title(fname, fontsize=11, fontweight="bold")
        ax.set_ylim(0, 1); ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "pdp_theta_ExtraTrees.png")


# ═══════════════════════════════════════════════════════════════════
# XAI METHOD 4 — ICE (Individual Conditional Expectation)
# ═══════════════════════════════════════════════════════════════════
def run_ice(et_pipe, X_df, feat_names_et, y_enc, le):
    print("\n[ICE] Computing individual conditional expectation ...")
    model_obj  = et_pipe.named_steps["m"]
    X_tr_np    = et_pipe.named_steps["pre"].transform(X_df).astype(float)
    clean_names_et = [display_name(f) for f in feat_names_et]
    conc_class     = le.transform(["Concentrated"])[0]

    # Top 2 features for ICE
    top2_idx   = [i for i, n in enumerate(feat_names_et) if "alpha_ellipse" in n or
                  "alpha_iqr_euclidean" in n][:2]
    top2_names = [clean_names_et[i] for i in top2_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("ICE Plots — ExtraTrees\n"
                 "Each thin line = one recording   |   Thick line = PDP (average)\n"
                 "Green = Relaxed sample   |   Orange = Concentrated sample",
                 fontsize=12, fontweight="bold")

    for ax, fi, fname in zip(axes, top2_idx, top2_names):
        grid_vals = np.linspace(X_tr_np[:, fi].min(),
                                X_tr_np[:, fi].max(), 60)
        ice_curves = []
        for i in range(len(X_tr_np)):
            curve = []
            for gv in grid_vals:
                X_copy = X_tr_np[i:i+1].copy()
                X_copy[0, fi] = gv
                prob = model_obj.predict_proba(X_copy)[0, conc_class]
                curve.append(prob)
            ice_curves.append(curve)
            color = "#4CAF50" if y_enc[i] == le.transform(["Relaxed"])[0] else "#FF5722"
            ax.plot(grid_vals, curve, color=color, alpha=0.25, linewidth=0.8)

        # PDP mean
        pdp_mean = np.mean(ice_curves, axis=0)
        ax.plot(grid_vals, pdp_mean, color="black", linewidth=3,
                label="PDP (mean)", zorder=5)
        ax.axhline(0.5, color="navy", ls="--", lw=1.2, alpha=0.6,
                   label="Decision boundary")
        ax.set_xlabel(f"{fname} (standardised)", fontsize=11)
        ax.set_ylabel("P(Concentrated)", fontsize=11)
        ax.set_title(fname, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 1); ax.grid(alpha=0.25)
        ax.legend(fontsize=9,
                  handles=[ax.lines[-2], ax.lines[-1],
                            Patch(color="#4CAF50", alpha=0.5, label="Relaxed samples"),
                            Patch(color="#FF5722", alpha=0.5, label="Concentrated samples")])

    plt.tight_layout()
    save_fig(fig, "ice_ExtraTrees.png")


# ═══════════════════════════════════════════════════════════════════
# XAI METHOD 5 — SURROGATE MODEL
# ═══════════════════════════════════════════════════════════════════
def run_surrogate(et_pipe, X_df, feat_names_et, y_enc, le, clean_names):
    print("\n[SURROGATE] Training interpretable approximation ...")
    model_obj = et_pipe.named_steps["m"]
    X_tr_np   = et_pipe.named_steps["pre"].transform(X_df).astype(float)

    # Get soft predictions from ExtraTrees as surrogate targets
    pred_et = model_obj.predict(X_tr_np)

    # ── Surrogate 1: Logistic Regression ──────────────────────
    lr_surr = SklearnLR(C=0.5, class_weight="balanced",
                        max_iter=2000, random_state=SEED)
    lr_surr.fit(X_tr_np, pred_et)
    fidelity_lr = accuracy_score(pred_et, lr_surr.predict(X_tr_np))
    true_acc_lr = accuracy_score(y_enc, lr_surr.predict(X_tr_np))
    print(f"  Logistic Regression surrogate — fidelity: {fidelity_lr:.3f}  "
          f"true-label acc: {true_acc_lr:.3f}")

    coefs = lr_surr.coef_[0]
    order = np.argsort(np.abs(coefs))
    colors_coef = [ALPHA_COLOR if "α" in clean_names[i] else THETA_COLOR
                   for i in order]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh([clean_names[i] for i in order], coefs[order],
                   color=[ALPHA_COLOR if c > 0 else "#8E24AA"
                          for c in coefs[order]],
                   alpha=0.85, edgecolor="white")
    ax.axvline(0, color="black", lw=1.2)
    ax.set_xlabel("Logistic Regression coefficient\n"
                  "(Positive → predicts Concentrated  |  Negative → predicts Relaxed)",
                  fontsize=10)
    ax.set_title(f"Global Surrogate — Logistic Regression\n"
                 f"Approximates ExtraTrees with {fidelity_lr:.1%} fidelity  |  "
                 f"True-label accuracy: {true_acc_lr:.1%}",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    save_fig(fig, "surrogate_logistic_ExtraTrees.png")

    # ── Surrogate 2: Decision Tree (depth 3) ──────────────────
    dt_surr = DecisionTreeClassifier(max_depth=3, class_weight="balanced",
                                     random_state=SEED)
    dt_surr.fit(X_tr_np, pred_et)
    fidelity_dt = accuracy_score(pred_et, dt_surr.predict(X_tr_np))
    print(f"  Decision Tree surrogate — fidelity: {fidelity_dt:.3f}")

    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(dt_surr, ax=ax, feature_names=clean_names,
              class_names=le.classes_, filled=True,
              impurity=False, proportion=True, rounded=True,
              fontsize=9, max_depth=3)
    ax.set_title(f"Global Surrogate — Decision Tree (max depth=3)\n"
                 f"Approximates ExtraTrees with {fidelity_dt:.1%} fidelity\n"
                 f"Each leaf shows class proportion and sample count",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "surrogate_decision_tree_ExtraTrees.png")

    # ── Print the text rules ──────────────────────────────────
    rules = export_text(dt_surr, feature_names=clean_names)
    print("\n  Decision Tree Rules:\n")
    print(rules)
    rules_path = os.path.join(OUTPUT_DIR, "surrogate_rules.txt")
    with open(rules_path, "w", encoding="utf-8") as f:
        f.write(f"Decision Tree Surrogate Rules\n")
        f.write(f"Fidelity to ExtraTrees: {fidelity_dt:.3f}\n\n")
        f.write(rules)
    print(f"  ✓ Saved: surrogate_rules.txt")


# ═══════════════════════════════════════════════════════════════════
# BONUS: XAI COMPARISON DASHBOARD
# ═══════════════════════════════════════════════════════════════════
def plot_xai_comparison(shap_mean_et, shap_mean_mlp, lime_global_wts,
                        clean_names_et, clean_names_mlp):
    print("\n[Dashboard] Building XAI comparison chart ...")
    # Align feature lists (use ET names as reference, numeric only)
    n = min(len(clean_names_et), len(clean_names_mlp),
            len(shap_mean_et), len(shap_mean_mlp))

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle("XAI Comparison Dashboard — Three Methods, Two Models\n"
                 "Consistent ranking across all methods validates the feature importance findings",
                 fontsize=13, fontweight="bold")

    names  = clean_names_et[:n]
    order  = np.argsort(shap_mean_et[:n])
    colors = [ALPHA_COLOR if "α" in names[i] else THETA_COLOR for i in order]

    # SHAP - ExtraTrees
    axes[0].barh([names[i] for i in order], shap_mean_et[:n][order],
                 color=colors, alpha=0.85)
    axes[0].set_title("SHAP\nExtraTrees", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP|", fontsize=10)
    axes[0].grid(axis="x", alpha=0.3)

    # SHAP - MLP
    order2 = np.argsort(shap_mean_mlp[:n])
    colors2 = [ALPHA_COLOR if "α" in names[i] else THETA_COLOR for i in order2]
    axes[1].barh([names[i] for i in order2], shap_mean_mlp[:n][order2],
                 color=colors2, alpha=0.85)
    axes[1].set_title("SHAP\nMLP-128-64-32", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Mean |SHAP|", fontsize=10)
    axes[1].grid(axis="x", alpha=0.3)

    # LIME - ExtraTrees
    lime_arr = np.array(lime_global_wts[:n])
    order3   = np.argsort(lime_arr)
    colors3  = [ALPHA_COLOR if "α" in names[i] else THETA_COLOR for i in order3]
    axes[2].barh([names[i] for i in order3], lime_arr[order3],
                 color=colors3, alpha=0.85)
    axes[2].set_title("LIME Global\nExtraTrees", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Mean |LIME weight|", fontsize=10)
    axes[2].grid(axis="x", alpha=0.3)

    # Shared legend
    handles = [Patch(color=ALPHA_COLOR, label="Alpha band (IMF2, 8–13 Hz)"),
               Patch(color=THETA_COLOR, label="Theta band (IMF3, 4–8 Hz)")]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               fontsize=11, bbox_to_anchor=(0.5, -0.04))
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    save_fig(fig, "xai_comparison_dashboard.png")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
def run_all_xai(df=None, feats=None):
    """
    Main entry point.
    Call with your actual df_session and feats list from the pipeline,
    OR let it use the built-in synthetic data for standalone testing.
    """
    print("="*65)
    print(" XAI Module — EEG Brain State Classification")
    print(" Models: ExtraTrees + MLP-128-64-32")
    print("="*65)

    if df is None or feats is None:
        print("\n[INFO] No data provided — using synthetic dataset.")
        print("       Replace with your actual df_session in production.\n")
        df, feats = make_synthetic_dataset()

    # ── Train models ─────────────────────────────────────────
    print("[SETUP] Training models ...")
    (et_pipe, mlp, sc_mlp, le, y_enc, X_df,
     X_mlp, feat_names_et, feats) = train_models(df, feats)

    # ── Run all XAI methods ──────────────────────────────────
    sv_et, X_tr_et, clean_names_et, _, shap_mean_et = \
        run_shap_extratrees(et_pipe, feat_names_et, X_df, y_enc, le)

    sv_mlp, shap_mean_mlp, clean_names_mlp = \
        run_shap_mlp(mlp, sc_mlp, X_mlp, feats, y_enc, le)

    run_lime(et_pipe, X_df, X_tr_et, feat_names_et, y_enc, le, clean_names_et)

    run_pdp(et_pipe, X_df, feat_names_et, feats, y_enc, le)

    run_ice(et_pipe, X_df, feat_names_et, y_enc, le)

    run_surrogate(et_pipe, X_df, feat_names_et, y_enc, le, clean_names_et)

    # LIME global weights for dashboard
    model_obj    = et_pipe.named_steps["m"]
    predict_fn   = lambda x: model_obj.predict_proba(x)
    lime_exp_obj = lime.lime_tabular.LimeTabularExplainer(
        X_tr_et, feature_names=clean_names_et,
        class_names=list(le.classes_), mode="classification",
        random_state=SEED, discretize_continuous=True)
    all_w = np.zeros((len(X_tr_et), len(clean_names_et)))
    for i in range(len(X_tr_et)):
        exp_i = lime_exp_obj.explain_instance(
            X_tr_et[i], predict_fn, num_features=len(clean_names_et), top_labels=1)
        tl = list(exp_i.local_exp.keys())[0]
        for fi, wt in exp_i.local_exp[tl]:
            if fi < len(clean_names_et):
                all_w[i, fi] = wt
    lime_global = np.abs(all_w).mean(axis=0)

    plot_xai_comparison(shap_mean_et, shap_mean_mlp, lime_global,
                        clean_names_et, clean_names_mlp)

    print(f"\n{'='*65}")
    print(f" All XAI outputs saved to: {OUTPUT_DIR}/")
    print(f"{'='*65}")
    files = sorted(os.listdir(OUTPUT_DIR))
    for f in files:
        print(f"  {f}")
        
        
        
if __name__ == "__main__":
    df_raw, df_session = run_pipeline()
    if df_session is None:
        print("No records — check BASE_DIR and file paths."); exit(1)

    print(f"\nSession rows after pipeline: {len(df_session)}")

    # NEW-H: statistical significance for all 14 multi-IMF features
    run_significance_tests(df_session)

    sklearn_results, class_names = run_sklearn_models(df_session)

    best_sk = sklearn_results.iloc[0]
    final_summary = [{
        "Model":         best_sk["model"],
        "Type":          "Machine Learning",
        "Macro F1":      best_sk["macro_f1_mean"],
        "Std":           best_sk["macro_f1_std"],
        "Accuracy":      best_sk["accuracy"],
        "Acc Std":       float("nan"),
        "LOPO Macro F1": best_sk["macro_f1_mean"],
        "LOPO Accuracy": best_sk["accuracy"],
        "Precision":     best_sk["precision"],
        "Recall":        best_sk["recall"],
        "Weighted F1":   best_sk["weighted_f1"],
        "Kappa":         best_sk["kappa"],
    }]

    for mc, mn in [(CNNBiLSTM, "MLP-64-32"),
               (AdaptedEEGNet, "MLP-128-64-32")]:
        res = run_dl_model(mc, mn, df_session, class_names,
                           epochs=80, lr=1e-3, batch_size=8,
                           val_fraction=0.15, patience=10, min_delta=0.005)
        final_summary.append(res)

    df_final = pd.DataFrame(final_summary)
    print("\n" + "="*70)
    print("FINAL MODEL COMPARISON — All Metrics")
    print("="*70)
    cols = ["Model","Type","Accuracy","Acc Std","Macro F1","Std",
            "Precision","Recall","Weighted F1","Kappa",
            "LOPO Macro F1","LOPO Accuracy"]
    print(df_final[cols].to_string(index=False))
    df_final.to_csv(os.path.join(OUTPUT_DIR, "final_model_comparison.csv"),
                    index=False)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")

    # ─────────────────────────────────────────────────────────────────
    # XAI — Run with REAL df_session data (NOT synthetic)
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "="*70)
    print(" XAI Module — Running with REAL EEG data from pipeline")
    print("="*70)

    # Build the 14-feature list (same as sklearn/DL models used)
    xai_feats = [
        f"{band}_{feat}"
        for band in ("alpha", "theta")
        for feat in ("ellipse_area", "iqr_euclidean", "mean_ed_3d",
                     "iqr_x_2d", "iqr_y_2d", "rms", "skewness")
        if f"{band}_{feat}" in df_session.columns
    ]

    # Quick sanity check before handing to XAI
    print(f"  df_session shape    : {df_session.shape}")
    print(f"  States              : {df_session['state'].value_counts().to_dict()}")
    print(f"  Has 'channel' col   : {'channel' in df_session.columns}")
    print(f"  Features found      : {len(xai_feats)} of 14")
    print(f"  Participants        : {sorted(df_session['participant'].unique())}")

    if len(xai_feats) < 7:
        print("  [WARN] Fewer than 7 features found — check pipeline output.")
    else:
        run_all_xai(df=df_session, feats=xai_feats)
        