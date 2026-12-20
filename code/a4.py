"""
ECO346 Assignment 4 — Section B (FA24-BED-105)
Foreign remittance receipt across Pakistan's 126 PSLM 2019–20 districts.

Reads every input directly from the course GitHub repository (no local copies).
Generates publication-grade dark-palette SVG figures in figures/ and saves
verified summary numbers to code/a4_numbers.txt.
"""

import os
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
import mapclassify as mc

warnings.filterwarnings("ignore")

# ---------- Config & dark theme ----------
REG_LAST3 = 105  # FA24-BED-105
BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(OUT, exist_ok=True)

BG = "#0f141c"
PANEL = "#141b25"
TEXT = "#eef2f7"
MUTED = "#aab6c7"
BORDER_DIST = "#0b1017"
BORDER_PROV = "#cbd5e1"
NODATA_FACE = "#6c7584"
NODATA_HATCH = "#94a3b8"

# EXACT SAME 5-color dark sequential palette used across Q2.2 (both maps!) and Q3.2 (continuous)
PALETTE_5 = ["#1d3557", "#1f6f8b", "#2a9d8f", "#e9a825", "#e04f3e"]
SEQ_CMAP = LinearSegmentedColormap.from_list("pak_dark_seq", PALETTE_5, N=256)

SMALL_MARKER_COLOR = "#ffffff"
SMALL_MARKER_EDGE = "#0b0f16"
FOCUS_COLOR = "#ff4d6d"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "savefig.edgecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",
    "hatch.linewidth": 0.6,
})


def style_legend(leg, title_color=TEXT, text_color=TEXT):
    leg.get_frame().set_facecolor("#161f2c")
    leg.get_frame().set_edgecolor("#334155")
    leg.get_frame().set_linewidth(0.8)
    leg.get_frame().set_alpha(0.95)
    if leg.get_title():
        leg.get_title().set_color(title_color)
        leg.get_title().set_fontweight("bold")
    for t in leg.get_texts():
        t.set_color(text_color)


# ---------- Load data directly from course repo ----------
print("Loading datasets from course repository...")
pak = gpd.read_file(BASE + "geo/pak_districts_pslm2019.gpkg")
hh = pd.read_csv(BASE + "pslm_hh_subset.csv", low_memory=False)
codes = pd.read_csv(BASE + "geo/pslm2019_district_codes.csv")

hh = hh.copy()
hh["dist_code"] = hh["dist_code"].astype(int)
hh["prov_code"] = hh["prov_code"].astype(int)
codes["dist_code"] = codes["dist_code"].astype(int)
pak["dist_code_int"] = pak["dist_code"].astype("Int64")

# Focus district computed dynamically per assignment formula
k_focus = ((REG_LAST3 - 1) % len(codes)) + 1
focus_meta = codes.iloc[k_focus - 1]
focus_code = int(focus_meta["dist_code"])
focus_name_raw = str(focus_meta["pslm_name"]).title()

# Household indicator: receives foreign remittances if hh_inc_remit_for > 0; missing excluded
hh["remit_for"] = pd.to_numeric(hh["hh_inc_remit_for"], errors="coerce")
hh["remit_missing"] = hh["remit_for"].isna()

total_hh_rows = len(hh)
total_hh_missing = int(hh["remit_missing"].sum())
total_hh_valid = total_hh_rows - total_hh_missing

# Attach pslm_prov from map file so provincial aggregation literally uses pslm_prov
prov_lookup = pak.loc[pak["dist_code_int"].notna(), ["dist_code_int", "pslm_prov", "district"]].copy()
prov_lookup["dist_code"] = prov_lookup["dist_code_int"].astype(int)
hh = hh.merge(prov_lookup[["dist_code", "pslm_prov"]], on="dist_code", how="left")
assert hh["pslm_prov"].notna().all(), "Every household row must map to a pslm_prov!"
hh["pslm_prov"] = hh["pslm_prov"].astype(int)


def calc_dist_stats(g):
    d = g[~g["remit_missing"]]
    w = d["hhweight"].astype(float)
    pos = (d["remit_for"] > 0).astype(float)
    share = (w * pos).sum() / w.sum() * 100.0
    return pd.Series({
        "share": share,
        "n_hh": int(len(g)),
        "n_valid": int(len(d)),
        "n_pos": int(pos.sum()),
    })


dist = hh.groupby("dist_code").apply(calc_dist_stats, include_groups=False).reset_index()
dist["n_hh"] = dist["n_hh"].astype(int)
dist["n_valid"] = dist["n_valid"].astype(int)
dist["n_pos"] = dist["n_pos"].astype(int)
dist["dist_code_int"] = dist["dist_code"].astype("Int64")
dist = dist.merge(codes[["dist_code", "pslm_name"]], on="dist_code", how="left")
dist = dist.merge(prov_lookup[["dist_code", "pslm_prov", "district"]], on="dist_code", how="left")

# ---------- Q1: District shares and join ----------
merged_q1 = pak.merge(dist, on="dist_code_int", how="left")
n_map_value = int(merged_q1["share"].notna().sum())
n_unsurveyed = int(merged_q1["share"].isna().sum())
n_lt50 = int((dist["n_hh"] < 50).sum())
n_zero = int((dist["share"] == 0).sum())
n_pos_dist = int((dist["share"] > 0).sum())

print("\n=== Q1 ===")
print(f"Total households: {total_hh_rows} (valid: {total_hh_valid}, missing remit: {total_hh_missing})")
print(f"Map units receiving a value: {n_map_value} / {len(pak)} ({n_unsurveyed} unsurveyed)")
print(f"Districts with < 50 households: {n_lt50}")
print(f"Districts with share == 0: {n_zero} (positive: {n_pos_dist})")
print("\nDistricts with < 50 households:")
print(dist[dist["n_hh"] < 50].sort_values("dist_code")[["dist_code", "district", "n_hh", "n_valid", "n_pos", "share"]].to_string(index=False))

# ---------- Q2: Quantiles, Custom, Fisher-Jenks ----------
print("\n=== Q2 ===")
vals = dist["share"].to_numpy(dtype=float)

q = mc.Quantiles(vals, k=5)
q_counts = np.bincount(q.yb, minlength=5)
print("Five-class Quantiles breaks (upper, %):", np.round(q.bins, 4).tolist())
print("Five-class Quantiles counts:", q_counts.tolist())

fj = mc.FisherJenks(vals, k=5)
fj_counts = np.bincount(fj.yb, minlength=5)
fj_zero_in_c1 = int(((vals == 0) & (fj.yb == 0)).sum())
fj_pos_in_c1 = int(((vals > 0) & (fj.yb == 0)).sum())
print("Fisher–Jenks (k=5) breaks (upper, %):", np.round(fj.bins, 4).tolist())
print("Fisher–Jenks (k=5) counts:", fj_counts.tolist(), f"(class 1 = {fj_zero_in_c1} zeros + {fj_pos_in_c1} positives)")

# Custom classification: 0 as its own class + 4 Fisher-Jenks classes on positive districts
nz = dist.loc[dist["share"] > 0, "share"].to_numpy(dtype=float)
fj_nz = mc.FisherJenks(nz, k=4)
custom_bins = [0.0] + [float(b) for b in fj_nz.bins]


def classify_custom(s):
    if pd.isna(s):
        return np.nan
    if s == 0:
        return 0
    for i, b in enumerate(fj_nz.bins):
        if s <= b:
            return i + 1
    return 4


def classify_fj(s):
    if pd.isna(s):
        return np.nan
    for i, b in enumerate(fj.bins):
        if s <= b:
            return i
    return 4


dist["class_custom"] = dist["share"].apply(classify_custom)
dist["class_fj"] = dist["share"].apply(classify_fj)
custom_counts = [int((dist["class_custom"] == i).sum()) for i in range(5)]

print("Custom breaks (upper, %):", [round(b, 4) for b in custom_bins])
print("Custom counts:", custom_counts)

custom_labels = [
    f"0.00% exactly  (n={custom_counts[0]})",
    f">0.00 – {fj_nz.bins[0]:.2f}%  (n={custom_counts[1]})",
    f"{fj_nz.bins[0]:.2f} – {fj_nz.bins[1]:.2f}%  (n={custom_counts[2]})",
    f"{fj_nz.bins[1]:.2f} – {fj_nz.bins[2]:.2f}%  (n={custom_counts[3]})",
    f"{fj_nz.bins[2]:.2f} – {fj_nz.bins[3]:.2f}%  (n={custom_counts[4]})",
]
fj_labels = []
for i, b in enumerate(fj.bins):
    lo = 0.0 if i == 0 else fj.bins[i - 1]
    fj_labels.append(f"{lo:.2f} – {b:.2f}%  (n={int(fj_counts[i])})")

# Prepare projected GeoDataFrames (UTM Zone 42N, EPSG:32642)
plot = pak.merge(
    dist[["dist_code_int", "share", "n_hh", "n_valid", "n_pos", "class_custom", "class_fj"]],
    on="dist_code_int",
    how="left",
).to_crs(epsg=32642)

# Province boundaries overlay for visual clarity
prov_borders = plot[plot["pslm_prov"].notna()].dissolve(by="pslm_prov").reset_index()
ns = plot[plot["in_pslm"] == 0]
surveyed = plot[plot["in_pslm"] == 1]


def add_small_markers(ax, gdf):
    small = gdf[(gdf["n_hh"].notna()) & (gdf["n_hh"] < 50)]
    xs = [r.geometry.representative_point().x for _, r in small.iterrows()]
    ys = [r.geometry.representative_point().y for _, r in small.iterrows()]
    ax.scatter(
        xs, ys, s=46, marker="D", facecolor="none", edgecolor="#0b0f16", linewidth=2.4, zorder=6
    )
    ax.scatter(
        xs, ys, s=46, marker="D", facecolor=SMALL_MARKER_COLOR, edgecolor="#0b0f16", linewidth=0.9, zorder=7
    )


def plot_focus_outline(ax, gdf, label=False):
    fsub = gdf[gdf["dist_code_int"] == focus_code]
    if len(fsub):
        fsub.boundary.plot(ax=ax, color=FOCUS_COLOR, linewidth=1.6, zorder=8)
        if label:
            pt = fsub.iloc[0].geometry.representative_point()
            ax.annotate(
                f"Focus: {focus_name_raw}\n(0.0%, n=79)",
                xy=(pt.x, pt.y), xytext=(48, -28), textcoords="offset points",
                fontsize=6.8, fontweight="bold", color="#f8fafc", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f141c", edgecolor=FOCUS_COLOR, linewidth=0.8, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=FOCUS_COLOR, lw=0.9, shrinkA=0, shrinkB=2),
                zorder=9,
            )


# ---------- Q2.2 Side-by-side maps (EXACT SAME 5-color palette) ----------
print("\n=== Q2.2 Map ===")
fig, axes = plt.subplots(1, 2, figsize=(16, 8.6), gridspec_kw={"wspace": 0.05})
fig.patch.set_facecolor(BG)

specs = [
    ("class_custom", custom_labels, "Custom: Zero Own Class + 4 FJ Classes (>0%)",
     "Separates 43 exact-zero districts from positive shares"),
    ("class_fj", fj_labels, "Fisher–Jenks Natural Breaks (k = 5)",
     "Lumps 43 zeros + 28 low positives into class 1 (n = 71)"),
]
for ax, (col, labels, ptitle, psub) in zip(axes, specs):
    ax.set_facecolor(PANEL)
    ns.plot(ax=ax, color=NODATA_FACE, edgecolor=BORDER_DIST, linewidth=0.35, zorder=1)
    for cls in range(5):
        sub = surveyed[surveyed[col] == cls]
        if len(sub):
            sub.plot(ax=ax, color=PALETTE_5[cls], edgecolor=BORDER_DIST, linewidth=0.35, zorder=2)
    prov_borders.boundary.plot(ax=ax, color=BORDER_PROV, linewidth=0.95, alpha=0.75, zorder=4)
    add_small_markers(ax, plot)
    plot_focus_outline(ax, plot, label=(col == "class_custom"))

    ax.set_title(f"{ptitle}\n", fontsize=11.5, fontweight="bold", color=TEXT, pad=12)
    ax.text(0.5, 1.01, psub, transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=MUTED)

    handles = [
        mpatches.Patch(facecolor=PALETTE_5[i], edgecolor="#0b0f16", linewidth=0.7, label=labels[i])
        for i in range(5)
    ]
    handles.append(
        mpatches.Patch(
            facecolor=NODATA_FACE, edgecolor=NODATA_HATCH, linewidth=0.7,
            label="Not surveyed (GB, AJK, 5 Balochistan dists.)"
        )
    )
    handles.append(
        Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=SMALL_MARKER_COLOR,
               markeredgecolor=SMALL_MARKER_EDGE, markersize=6, label="< 50 households (n = 7, all Balochistan)")
    )
    handles.append(
        mpatches.Patch(facecolor="none", edgecolor=FOCUS_COLOR, linewidth=1.6,
                       label=f"Focus district: {focus_name_raw} ({focus_code})")
    )
    leg = ax.legend(
        handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.015),
        fontsize=6.9, title="Share of HHs receiving foreign remittances (%)",
        title_fontsize=7.1, frameon=True, borderpad=0.6,
    )
    style_legend(leg)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#2c384b")
        spine.set_linewidth(0.9)

fig.text(
    0.5, 0.945,
    "Foreign Remittance Receipt by District in Pakistan, 2019–20 — Classification Comparison",
    ha="center", fontsize=15.5, fontweight="bold", color=TEXT,
)
fig.text(
    0.5, 0.908,
    "Same 5-color palette on both maps: custom zero-isolated breaks (left) vs. Fisher–Jenks natural breaks (right). "
    "Survey-weighted share of households (hh_inc_remit_for > 0).",
    ha="center", fontsize=9.2, color=MUTED,
)
fig.text(
    0.03, 0.02,
    "Projection: UTM Zone 42N (EPSG:32642)  |  Note: Missing hh_inc_remit_for excluded (19 of 19,556 HHs). Weights: hhweight.",
    fontsize=7.8, color=MUTED,
)
fig.text(
    0.97, 0.02,
    "Source: PSLM 2019–20 microdata; boundaries: DVTE repo (pak_districts_pslm2019)",
    ha="right", fontsize=7.8, color=MUTED,
)
plt.subplots_adjust(left=0.025, right=0.975, top=0.835, bottom=0.055)
plt.savefig(os.path.join(OUT, "q2_classification_comparison.svg"), format="svg", facecolor=BG)
plt.close()
print("Saved q2_classification_comparison.svg")

# ---------- Q3: Province vs District ----------
print("\n=== Q3 ===")
prov_names = {
    1: "Khyber Pakhtunkhwa",
    2: "Punjab (incl. Islamabad)",
    3: "Sindh",
    4: "Balochistan",
}
prov_short = {
    1: "Khyber\nPakhtunkhwa",
    2: "Punjab*",
    3: "Sindh",
    4: "Balochistan",
}


def wshare_series(g):
    d = g[~g["remit_missing"]]
    w = d["hhweight"].astype(float)
    return float((w * (d["remit_for"] > 0).astype(float)).sum() / w.sum() * 100.0)


prov_shares = {}
for p, name in prov_names.items():
    g = hh[hh["pslm_prov"] == p]
    prov_shares[p] = wshare_series(g)
    print(f"  pslm_prov={p} {name}: {prov_shares[p]:.4f}% (n_dist={g['dist_code'].nunique()}, n_hh={len(g)})")

# Confirm prov_code vs pslm_prov match
assert (hh["prov_code"] == hh["pslm_prov"]).all(), "prov_code and pslm_prov differ!"

# Print key extreme districts for README accuracy check
print("\nTop 8 districts overall:")
print(dist.nlargest(8, "share")[["dist_code", "district", "pslm_prov", "share", "n_hh", "n_pos"]].to_string(index=False))
print("\nTop 5 Balochistan districts:")
print(dist[dist["pslm_prov"] == 4].nlargest(5, "share")[["dist_code", "district", "share", "n_hh", "n_pos"]].to_string(index=False))
print("\nTop 5 Sindh districts:")
print(dist[dist["pslm_prov"] == 3].nlargest(5, "share")[["dist_code", "district", "share", "n_hh", "n_pos"]].to_string(index=False))
print("\nTop 6 Punjab (incl. Islamabad) districts:")
print(dist[dist["pslm_prov"] == 2].nlargest(6, "share")[["dist_code", "district", "share", "n_hh", "n_pos"]].to_string(index=False))

# Province map (dissolve by pslm_prov; unsurveyed = NaN)
pak_p = pak.copy()
pak_p["prov_group"] = pak_p["pslm_prov"]
prov_map = pak_p.dissolve(by="prov_group", dropna=False).reset_index()
prov_map["share"] = prov_map["prov_group"].map(prov_shares)
prov_map = prov_map.to_crs(epsg=32642)

vmax_q3 = float(max(dist["share"].max(), max(prov_shares.values())))
norm_q3 = Normalize(vmin=0.0, vmax=vmax_q3)

fig, axes = plt.subplots(1, 2, figsize=(16, 8.6), gridspec_kw={"wspace": 0.05})
fig.patch.set_facecolor(BG)

# Left: Province map
ax = axes[0]
ax.set_facecolor(PANEL)
ns_p = prov_map[prov_map["prov_group"].isna()]
sv_p = prov_map[prov_map["prov_group"].notna()]
ns_p.plot(ax=ax, color=NODATA_FACE, edgecolor=BORDER_DIST, linewidth=0.35, zorder=1)
sv_p.plot(column="share", ax=ax, cmap=SEQ_CMAP, norm=norm_q3, edgecolor=BORDER_PROV, linewidth=0.9, legend=False, zorder=2)

# Clean province labels positioned carefully
prov_offsets = {1: (-26, 20), 2: (10, -8), 3: (0, -8), 4: (-8, -4)}
for _, r in sv_p.iterrows():
    pg = int(r["prov_group"])
    pt = r.geometry.representative_point()
    dx, dy = prov_offsets.get(pg, (0, 0))
    ax.annotate(
        f"{prov_short[pg]}\n{r['share']:.1f}%",
        xy=(pt.x, pt.y), xytext=(dx, dy), textcoords="offset points",
        ha="center", va="center", fontsize=8.4 if pg == 1 else 9.2, fontweight="bold", color="#f8fafc",
        path_effects=[pe.withStroke(linewidth=2.8, foreground="#0b1017")],
        zorder=5,
    )
ax.set_title("Province View (pslm_prov, 4 provinces)\n", fontsize=11.5, fontweight="bold", color=TEXT, pad=12)
ax.text(0.5, 1.01, "*Islamabad (7.3%) grouped with Punjab", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=MUTED)
handles_p = [
    mpatches.Patch(
        facecolor=NODATA_FACE, edgecolor=NODATA_HATCH, linewidth=0.7,
        label="Not surveyed (GB, AJK, 5 Balochistan dists.)"
    )
]
leg_p = ax.legend(handles=handles_p, loc="lower right", bbox_to_anchor=(0.99, 0.015), fontsize=7.2, frameon=True)
style_legend(leg_p)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_edgecolor("#2c384b")
    spine.set_linewidth(0.9)

# Right: District map on exact same color scale
ax = axes[1]
ax.set_facecolor(PANEL)
ns.plot(ax=ax, color=NODATA_FACE, edgecolor=BORDER_DIST, linewidth=0.35, zorder=1)
surveyed.plot(column="share", ax=ax, cmap=SEQ_CMAP, norm=norm_q3, edgecolor=BORDER_DIST, linewidth=0.3, legend=False, zorder=2)
prov_borders.boundary.plot(ax=ax, color=BORDER_PROV, linewidth=0.95, alpha=0.75, zorder=4)
add_small_markers(ax, plot)
plot_focus_outline(ax, plot, label=False)

# Annotate key contrasting districts: Hangu (highest), Gujrat (Punjab outlier), Nushki (Balochistan highest)
dist_ann = [
    (109, "Hangu: 37.7%\n(KP max)", (-58, 22), "#e04f3e"),
    (210, "Gujrat: 29.1%\n(Punjab max)", (46, 12), "#e9a825"),
    (421, "Nushki: 2.3%\n(Baloch. max)", (-56, 26), "#38bdf8"),
]
for dcode, lbl, (dx, dy), ec in dist_ann:
    sub = plot[plot["dist_code_int"] == dcode]
    if len(sub):
        pt = sub.iloc[0].geometry.representative_point()
        ax.annotate(
            lbl, xy=(pt.x, pt.y), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.9, fontweight="bold", color="#f8fafc", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f141c", edgecolor=ec, linewidth=0.8, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=ec, lw=0.85, shrinkA=0, shrinkB=2),
            zorder=9,
        )

ax.set_title("District View (126 PSLM districts)\n", fontsize=11.5, fontweight="bold", color=TEXT, pad=12)
ax.text(0.5, 1.01, "Reveals hotspots hidden by provincial averages", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=MUTED)
handles_d = [
    mpatches.Patch(
        facecolor=NODATA_FACE, edgecolor=NODATA_HATCH, linewidth=0.7,
        label="Not surveyed (GB, AJK, 5 Balochistan dists.)"
    ),
    Line2D([0], [0], marker="D", linestyle="none", markerfacecolor=SMALL_MARKER_COLOR,
           markeredgecolor=SMALL_MARKER_EDGE, markersize=6, label="< 50 households (n = 7)"),
    mpatches.Patch(facecolor="none", edgecolor=FOCUS_COLOR, linewidth=1.6,
                   label=f"Focus: {focus_name_raw} ({focus_code}, 0.0%)"),
]
leg_d = ax.legend(handles=handles_d, loc="lower right", bbox_to_anchor=(0.99, 0.015), fontsize=7.2, frameon=True)
style_legend(leg_d)
ax.set_xlabel("")
ax.set_ylabel("")
ax.set_xticks([])
ax.set_yticks([])
for spine in ax.spines.values():
    spine.set_edgecolor("#2c384b")
    spine.set_linewidth(0.9)

# Shared horizontal colorbar
sm = plt.cm.ScalarMappable(cmap=SEQ_CMAP, norm=norm_q3)
sm.set_array([])
cax = fig.add_axes([0.28, 0.085, 0.44, 0.025])
cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
cbar.set_label("Share of households receiving foreign remittances (%)", fontsize=9.5, color=TEXT, labelpad=6)
cbar.set_ticks([0, 5, 10, 15, 20, 25, 30, 35, vmax_q3])
cbar.set_ticklabels(["0", "5", "10", "15", "20", "25", "30", "35", f"{vmax_q3:.1f}"])
cbar.ax.tick_params(colors=MUTED, labelsize=8.5, length=3)
cbar.outline.set_edgecolor("#334155")
cbar.outline.set_linewidth(0.8)

fig.text(
    0.5, 0.948,
    "Foreign Remittance Receipt in Pakistan, 2019–20 — Province vs. District View",
    ha="center", fontsize=15.5, fontweight="bold", color=TEXT,
)
fig.text(
    0.5, 0.91,
    "Common continuous color scale (0% to 37.7%): provincial averages hide extreme within-province variation (e.g., Gujrat 29.1% vs. Punjab 5.6%).",
    ha="center", fontsize=9.2, color=MUTED,
)
fig.text(
    0.03, 0.02,
    "Projection: UTM Zone 42N (EPSG:32642)  |  hh_inc_remit_for > 0; missing excluded (19 HHs); weights: hhweight.",
    fontsize=7.8, color=MUTED,
)
fig.text(
    0.97, 0.02,
    "Source: PSLM 2019–20 microdata; boundaries: DVTE repo (pak_districts_pslm2019)",
    ha="right", fontsize=7.8, color=MUTED,
)
plt.subplots_adjust(left=0.025, right=0.975, top=0.84, bottom=0.145)
plt.savefig(os.path.join(OUT, "q3_province_vs_district.svg"), format="svg", facecolor=BG)
plt.close()
print("Saved q3_province_vs_district.svg")

# ---------- Q4: Focus district ----------
print("\n=== Q4 ===")
focus = dist[dist["dist_code"] == focus_code].iloc[0]
fj_class_1based = int(focus["class_fj"]) + 1
print(f"k = (({REG_LAST3}-1) mod {len(codes)}) + 1 = {k_focus}")
print(f"Focus district: {focus['district']} (code {focus_code}, pslm_prov={int(focus['pslm_prov'])})")
print(f"Share: {focus['share']:.6f}%, n_hh: {int(focus['n_hh'])}, n_valid: {int(focus['n_valid'])}, n_pos: {int(focus['n_pos'])}")
print(f"Fisher–Jenks class (1=lowest): {fj_class_1based} ({fj_labels[int(focus['class_fj'])]})")
print(f"Custom class: {int(focus['class_custom'])} ({custom_labels[int(focus['class_custom'])]})")

# ---------- Q5: Redesign — Sorted dot/lollipop plot of all 126 districts ----------
print("\n=== Q5 Redesign ===")
d2 = dist.sort_values(["share", "n_hh", "district"], ascending=[True, True, False]).reset_index(drop=True)
d2["small"] = d2["n_hh"] < 50
d2["is_zero"] = d2["share"] == 0
d2["is_focus"] = d2["dist_code"] == focus_code

fig, ax = plt.subplots(figsize=(11.5, 17.5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(PANEL)

y = np.arange(len(d2))

# Subtle shaded band highlighting original Fisher-Jenks Class 1 (0.00 - 2.75%)
ax.axvspan(0, float(fj.bins[0]), color="#334155", alpha=0.22, zorder=0)
ax.text(
    float(fj.bins[0]) / 2.0, len(d2) + 0.5,
    "Original FJ\nClass 1\n(n = 71)",
    ha="center", va="bottom", fontsize=7.0, color="#94a3b8", fontweight="bold",
)

# Subtle dotted lines for original Fisher-Jenks upper breaks
for b in fj.bins[:-1]:
    ax.axvline(float(b), color="#64748b", linestyle=":", linewidth=0.8, alpha=0.65, zorder=1)

# Labeled dashed vertical provincial weighted averages
prov_line_specs = [
    (3, "#94a3b8", "--", "Sindh\n0.3%", (0.4, 26), "left"),
    (4, "#c084fc", "-.", "Baloch.\n0.4%", (0.4, 10), "left"),
    (2, "#f59e0b", "--", "Punjab* avg\n5.6%", (5.6, 127.8), "center"),
    (1, "#38bdf8", "--", "KP avg\n12.7%", (12.7, 127.8), "center"),
]
for pcode, pcol, ls, plbl, _, _ in prov_line_specs:
    ax.axvline(prov_shares[pcode], color=pcol, linestyle=ls, linewidth=1.25, alpha=0.85, zorder=2)

# Direct labels for province averages along top (Punjab & KP) and mid-panel (Sindh & Balochistan)
ax.text(prov_shares[1], len(d2) + 0.7, "KP avg\n12.7%", ha="center", va="bottom",
        fontsize=7.6, fontweight="bold", color="#38bdf8")
ax.text(prov_shares[2], len(d2) + 0.7, "Punjab* avg\n5.6%", ha="center", va="bottom",
        fontsize=7.6, fontweight="bold", color="#f59e0b")
ax.annotate(
    "Sindh 0.3%  |  Balochistan 0.4%",
    xy=(prov_shares[4], 12), xytext=(4.8, 12),
    fontsize=7.2, fontweight="bold", color="#cbd5e1", va="center",
    bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f141c", edgecolor="#64748b", linewidth=0.7),
    arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=0.85),
    zorder=5,
)

# Stems + points by category
for i, r in d2.iterrows():
    if r["is_focus"]:
        col, mk, sz, ec, lw, z = FOCUS_COLOR, "*", 135, "#ffffff", 0.7, 6
    elif r["small"]:
        col, mk, sz, ec, lw, z = "#f59e0b", "^", 48, "#0b0f16", 0.7, 5
    elif r["is_zero"]:
        col, mk, sz, ec, lw, z = "#7c8ba1", "o", 26, "#0b0f16", 0.4, 4
    else:
        col, mk, sz, ec, lw, z = "#38bdf8", "o", 30, "#0b0f16", 0.45, 4
        ax.plot([0, r["share"]], [i, i], color="#2a4359", linewidth=0.7, zorder=2)
    ax.scatter(r["share"], i, c=col, marker=mk, s=sz, edgecolors=ec, linewidths=lw, zorder=z)

# Exact y-axis labels for ALL 126 districts (bold key/focus/small-n districts)
ylabels = [f"{r['district']}  (n={int(r['n_hh'])})" for _, r in d2.iterrows()]
ax.set_yticks(y)
ax.set_yticklabels(ylabels, fontsize=5.8)
for tick, (_, r) in zip(ax.get_yticklabels(), d2.iterrows()):
    if r["is_focus"]:
        tick.set_color(FOCUS_COLOR)
        tick.set_fontweight("bold")
        tick.set_fontsize(6.4)
    elif r["small"]:
        tick.set_color("#fbbf24")
        tick.set_fontweight("bold")
    elif r["share"] >= 20:
        tick.set_color("#f8fafc")
        tick.set_fontweight("bold")
    elif r["is_zero"]:
        tick.set_color("#94a3b8")
    else:
        tick.set_color("#dbe4ef")

# Direct value labels on top 10 + key reference districts + focus
for i, r in d2.iterrows():
    if r["share"] >= 18.0 or r["dist_code"] in {212, 231, 218, 421, 312}:
        ax.text(
            r["share"] + 0.55, i, f"{r['share']:.1f}%",
            va="center", ha="left", fontsize=5.9, fontweight="bold", color="#e2e8f0",
        )
    elif r["is_focus"]:
        ax.text(
            r["share"] + 0.85, i, "0.0%  ← FOCUS (Jaffarabad, n=79)",
            va="center", ha="left", fontsize=6.4, fontweight="bold", color=FOCUS_COLOR,
        )

ax.set_xlim(-0.8, 42.5)
ax.set_ylim(-1.2, len(d2) + 0.0)
ax.set_xlabel("Share of households receiving foreign remittances (%) — survey-weighted (hhweight)", fontsize=9.8, labelpad=8)
ax.grid(axis="x", color="#263244", linewidth=0.6, zorder=0)
ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 40])
ax.tick_params(axis="x", colors=MUTED, labelsize=8.8)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
for spine in ["left", "bottom"]:
    ax.spines[spine].set_edgecolor("#334155")
    ax.spines[spine].set_linewidth(0.8)

# Legend
handles_q5 = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor="#38bdf8", markeredgecolor="#0b0f16",
           markersize=6.5, label="Positive share, n ≥ 50 (n = 83)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="#7c8ba1", markeredgecolor="#0b0f16",
           markersize=6.0, label="Exact zero, n ≥ 50 (n = 36)"),
    Line2D([0], [0], marker="^", color="none", markerfacecolor="#f59e0b", markeredgecolor="#0b0f16",
           markersize=7.5, label="Small sample n < 50 — all 0.0% (n = 7)"),
    Line2D([0], [0], marker="*", color="none", markerfacecolor=FOCUS_COLOR, markeredgecolor="#ffffff",
           markersize=10.5, label=f"Focus: {focus_name_raw} ({focus_code}, 0.0%, n = 79)"),
    Line2D([0], [0], color="#64748b", linestyle=":", linewidth=1.2, label="Original Fisher–Jenks breaks (2.75, 8.39, 15.84, 25.89%)"),
]
leg_q5 = ax.legend(
    handles=handles_q5, loc="lower right", bbox_to_anchor=(0.985, 0.012),
    fontsize=7.6, frameon=True, title="District categories & reference lines", title_fontsize=8.0,
)
style_legend(leg_q5)

fig.text(
    0.5, 0.968,
    "Foreign Remittance Receipt Across All 126 PSLM Districts, 2019–20",
    ha="center", fontsize=15.5, fontweight="bold", color=TEXT,
)
fig.text(
    0.5, 0.949,
    "Redesign (sorted dot/lollipop plot): exposes exact values, isolates 43 exact zeros from 28 low positives in FJ Class 1,\n"
    "flags all 7 small-sample districts (n < 50), and shows within-province spread against weighted provincial averages.",
    ha="center", fontsize=9.0, color=MUTED,
)
fig.text(
    0.03, 0.013,
    "Projection: n/a (non-map statistical chart)  |  *Punjab includes Islamabad (7.3%, n = 165). Missing hh_inc_remit_for excluded (19 HHs).",
    fontsize=7.7, color=MUTED,
)
fig.text(
    0.97, 0.013,
    "Source: PSLM 2019–20 microdata (hh_inc_remit_for > 0; weights: hhweight)",
    ha="right", fontsize=7.7, color=MUTED,
)
plt.subplots_adjust(left=0.21, right=0.965, top=0.908, bottom=0.055)
plt.savefig(os.path.join(OUT, "q5_redesign_dotplot.svg"), format="svg", facecolor=BG)
plt.close()
print("Saved q5_redesign_dotplot.svg")

# ---------- Save verified numbers ----------
out_txt = os.path.join(SCRIPT_DIR, "a4_numbers.txt")
with open(out_txt, "w", encoding="utf-8") as f:
    f.write("ECO346 A4 Verified Numbers (FA24-BED-105)\n")
    f.write("=" * 48 + "\n")
    f.write(f"Total households: {total_hh_rows} (valid: {total_hh_valid}, missing: {total_hh_missing})\n")
    f.write(f"Map units with value: {n_map_value}/{len(pak)} ({n_unsurveyed} unsurveyed)\n")
    f.write(f"Districts < 50 hh: {n_lt50}\n")
    f.write(f"Districts share == 0: {n_zero} (positive: {n_pos_dist})\n")
    f.write(f"Quantile breaks (upper, %): {[round(float(x), 4) for x in q.bins]}\n")
    f.write(f"Quantile counts: {q_counts.tolist()}\n")
    f.write(f"Fisher-Jenks breaks (upper, %): {[round(float(x), 4) for x in fj.bins]}\n")
    f.write(f"Fisher-Jenks counts: {fj_counts.tolist()} (class 1 = {fj_zero_in_c1} zeros + {fj_pos_in_c1} positives)\n")
    f.write(f"Custom breaks (upper, %): {[round(float(x), 4) for x in custom_bins]}\n")
    f.write(f"Custom counts: {custom_counts}\n")
    for p, name in prov_names.items():
        f.write(f"Province {name} (pslm_prov={p}): {prov_shares[p]:.6f}%\n")
    f.write(f"Focus k={k_focus}: {focus['district']} ({focus_code}) share={focus['share']:.6f}%, "
            f"n_hh={int(focus['n_hh'])}, n_valid={int(focus['n_valid'])}, n_pos={int(focus['n_pos'])}, "
            f"FJ class (1-based)={fj_class_1based}\n")
    f.write("\nDistricts with < 50 households:\n")
    f.write(dist[dist["n_hh"] < 50].sort_values("dist_code")[["dist_code", "district", "n_hh", "share"]].to_string(index=False) + "\n")
    f.write("\nTop 10 districts overall:\n")
    f.write(dist.nlargest(10, "share")[["dist_code", "district", "pslm_prov", "share", "n_hh", "n_pos"]].to_string(index=False) + "\n")
    f.write("\nTop 5 Balochistan districts:\n")
    f.write(dist[dist["pslm_prov"] == 4].nlargest(5, "share")[["dist_code", "district", "share", "n_hh", "n_pos"]].to_string(index=False) + "\n")
    f.write("\nTop 5 Sindh districts:\n")
    f.write(dist[dist["pslm_prov"] == 3].nlargest(5, "share")[["dist_code", "district", "share", "n_hh", "n_pos"]].to_string(index=False) + "\n")
    f.write("\nTop 5 Punjab (incl. Islamabad) districts:\n")
    f.write(dist[dist["pslm_prov"] == 2].nlargest(5, "share")[["dist_code", "district", "share", "n_hh", "n_pos"]].to_string(index=False) + "\n")
print("Saved a4_numbers.txt")
