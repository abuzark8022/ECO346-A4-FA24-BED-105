import io, os, urllib.request, warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import mapclassify as mc

warnings.filterwarnings("ignore")
BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)

# load data
pak = gpd.read_file(BASE + "geo/pak_districts_pslm2019.gpkg")
hh = pd.read_csv(BASE + "pslm_hh_subset.csv")
codes = pd.read_csv(BASE + "geo/pslm2019_district_codes.csv")

# clean types
hh["dist_code"] = hh["dist_code"].astype(int)
hh["prov_code"] = hh["prov_code"].astype(int)
codes["dist_code"] = codes["dist_code"].astype(int)
pak["dist_code_int"] = pak["dist_code"].astype("Int64")

# household receives foreign remittances if hh_inc_remit_for > 0; missing left out
hh["remit_for"] = pd.to_numeric(hh["hh_inc_remit_for"], errors="coerce")
hh["remit_missing"] = hh["remit_for"].isna()

def wshare(g):
    d = g[~g["remit_missing"]].copy()
    w = d["hhweight"].astype(float)
    share = (w * (d["remit_for"] > 0).astype(float)).sum() / w.sum() * 100
    return pd.Series({"share": share, "n_hh": len(g), "n_valid": len(d), "n_pos": int((d["remit_for"] > 0).sum())})

dist = hh.groupby("dist_code").apply(wshare).reset_index()
dist["dist_code_int"] = dist["dist_code"].astype("Int64")

# Q1
print("=== Q1 ===")
merged = pak.merge(dist, on="dist_code_int", how="left")
n_map_value = merged["share"].notna().sum()
n_lt50 = (dist["n_hh"] < 50).sum()
n_zero = (dist["share"] == 0).sum()
print(f"Map units receiving a value: {n_map_value}")
print(f"Districts with fewer than 50 households: {n_lt50}")
print(f"Districts with share exactly zero: {n_zero}")
print("Districts <50:")
print(dist[dist["n_hh"] < 50][["dist_code","n_hh","share"]].to_string(index=False))

# Q2 quantiles
print("\n=== Q2 ===")
vals = dist["share"].dropna().values
try:
    q = mc.Quantiles(vals, k=5)
    print("Quantile breaks:", q.bins)
    print("Quantile counts:", np.bincount(q.yb))
except Exception as e:
    print("Quantile error:", e)
    # show manual
    qs = np.quantile(vals, [0.2,0.4,0.6,0.8,1.0])
    print("Quantiles:", qs)

# Fisher-Jenks
fj = mc.FisherJenks(vals, k=5)
print("Fisher-Jenks breaks:", fj.bins)
print("Fisher-Jenks counts:", np.bincount(fj.yb))

# custom classification: 0 as own class, then 4 Fisher-Jenks classes on nonzero = 5 classes total
nz = dist.loc[dist["share"] > 0, "share"].values
fj_nz = mc.FisherJenks(nz, k=4)
print("Custom (0 own class + FJ on nonzero, 4 classes) breaks:", [0.0] + list(fj_nz.bins))
# assign classes
def classify_custom(s):
    if pd.isna(s):
        return np.nan
    if s == 0:
        return 0  # class 0 = zero
    # classes 1-4 based on fj_nz
    for i, b in enumerate(fj_nz.bins):
        if s <= b:
            return i + 1
    return len(fj_nz.bins)

def classify_fj(s):
    if pd.isna(s):
        return np.nan
    for i, b in enumerate(fj.bins):
        if s <= b:
            return i
    return len(fj.bins) - 1

dist["class_custom"] = dist["share"].apply(classify_custom)
dist["class_fj"] = dist["share"].apply(classify_fj)

# labels
custom_labels = [
    "0 (no surveyed HH receives foreign remittances)",
    f">0 – {fj_nz.bins[0]:.2f}",
    f"{fj_nz.bins[0]:.2f} – {fj_nz.bins[1]:.2f}",
    f"{fj_nz.bins[1]:.2f} – {fj_nz.bins[2]:.2f}",
    f"{fj_nz.bins[2]:.2f} – {fj_nz.bins[3]:.2f}",
]
fj_labels = []
prev = 0.0
for i, b in enumerate(fj.bins):
    lo = 0.0 if i == 0 else fj.bins[i-1]
    fj_labels.append(f"{lo:.2f} – {b:.2f}")
print("Custom labels:", custom_labels)
print("FJ labels:", fj_labels)

# merge classes to map
plot = pak.merge(dist[["dist_code_int", "share", "n_hh", "class_custom", "class_fj"]], on="dist_code_int", how="left")
plot = plot.to_crs(epsg=4326) # plot in WGS84 / Plate Carree-like for readability; state projection
# actually use a local projected CRS for Pakistan? EPSG:32642 or just 4326 is fine but state it.
# better use EPSG:32642 (UTM zone 42N) for Pakistan
plot = plot.to_crs(epsg=32642)

# common palette (5 classes) - sequential
cmap = plt.cm.YlOrRd
custom_colors = {0: "#f7f7f7", 1: "#fed976", 2: "#feb24c", 3: "#fd8d3c", 4: "#bd0026"}
fj_colors = {i: cmap(0.15 + 0.8*i/4) for i in range(5)}

def add_small_markers(ax, gdf, col_n="n_hh"):
    small = gdf[(gdf[col_n].notna()) & (gdf[col_n] < 50)]
    for _, r in small.iterrows():
        pt = r.geometry.representative_point()
        ax.plot(pt.x, pt.y, marker="o", markersize=3.5, color="black", markerfacecolor="white", markeredgewidth=0.6, zorder=5)

def style_ax(ax, title):
    ax.set_title(title, fontsize=9)
    ax.set_axis_off()
    ax.annotate("Projection: UTM Zone 42N (EPSG:32642)", xy=(0.01, 0.01), xycoords="axes fraction", fontsize=6, color="#333")
    ax.annotate("Source: PSLM 2019–20 (household survey); district boundaries: DVTE repo (pak_districts_pslm2019)", xy=(0.01, 0.03), xycoords="axes fraction", fontsize=5, color="#333")

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Left: custom
ax = axes[0]
# not surveyed (in_pslm==0)
ns = plot[plot["in_pslm"] == 0]
surveyed = plot[plot["in_pslm"] == 1]
ns.plot(ax=ax, color="#d9d9d9", edgecolor="#777777", linewidth=0.3, hatch="///")
for cls in range(5):
    sub = surveyed[surveyed["class_custom"] == cls]
    if len(sub):
        sub.plot(ax=ax, color=custom_colors[cls], edgecolor="#666666", linewidth=0.25)
# missing among surveyed (shouldn't happen)
miss = surveyed[surveyed["class_custom"].isna()]
if len(miss):
    miss.plot(ax=ax, color="#d9d9d9", edgecolor="#777777", linewidth=0.3, hatch="///")
add_small_markers(ax, plot)
style_ax(ax, "Foreign remittance receipt by district, 2019–20 (custom classification)\nShare of households receiving foreign remittances (%)")
# legend
handles = [mpatches.Patch(facecolor=custom_colors[i], edgecolor="#666", label=custom_labels[i]) for i in range(5)]
handles.append(mpatches.Patch(facecolor="#d9d9d9", edgecolor="#777", hatch="///", label="Not surveyed (GB, AJK, 5 Balochistan districts)"))
handles.append(plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='white', markeredgecolor='black', markersize=5, label='< 50 households (marked)'))
ax.legend(handles=handles, loc='lower left', fontsize=5.5, frameon=True, title="Share of HHs receiving foreign remittances (%)", title_fontsize=6)

# Right: Fisher-Jenks
ax = axes[1]
ns.plot(ax=ax, color="#d9d9d9", edgecolor="#777777", linewidth=0.3, hatch="///")
for cls in range(5):
    sub = surveyed[surveyed["class_fj"] == cls]
    if len(sub):
        sub.plot(ax=ax, color=fj_colors[cls], edgecolor="#666666", linewidth=0.25)
miss = surveyed[surveyed["class_fj"].isna()]
if len(miss):
    miss.plot(ax=ax, color="#d9d9d9", edgecolor="#777777", linewidth=0.3, hatch="///")
add_small_markers(ax, plot)
style_ax(ax, "Foreign remittance receipt by district, 2019–20 (Fisher–Jenks, k=5)\nShare of households receiving foreign remittances (%)")
handles = [mpatches.Patch(facecolor=fj_colors[i], edgecolor="#666", label=fj_labels[i]) for i in range(5)]
handles.append(mpatches.Patch(facecolor="#d9d9d9", edgecolor="#777", hatch="///", label="Not surveyed (GB, AJK, 5 Balochistan districts)"))
handles.append(plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='white', markeredgecolor='black', markersize=5, label='< 50 households (marked)'))
ax.legend(handles=handles, loc='lower left', fontsize=5.5, frameon=True, title="Share of HHs receiving foreign remittances (%)", title_fontsize=6)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "q2_classification_comparison.svg"), format="svg")
plt.close()
print("saved q2_classification_comparison.svg")

# Q3 province aggregation (Islamabad grouped with Punjab)
print("\n=== Q3 ===")
hh2 = hh.copy()
# prov_code 1=KP,2=Punjab (includes ICT dist 212),3=Sindh,4=Balochistan as confirmed
prov_names = {1: "Khyber Pakhtunkhwa", 2: "Punjab (incl. Islamabad)", 3: "Sindh", 4: "Balochistan"}
def wshare_plain(g):
    d = g[~g["remit_missing"]]
    w = d["hhweight"].astype(float)
    return (w * (d["remit_for"] > 0).astype(float)).sum() / w.sum() * 100
prov_shares = {}
for p, name in prov_names.items():
    g = hh2[hh2["prov_code"] == p]
    prov_shares[p] = wshare_plain(g)
    print(f"{name}: {prov_shares[p]:.4f}% (n_districts={g['dist_code'].nunique()}, n_hh={len(g)})")

# build province map by dissolving districts
pak_prov = pak.copy()
# assign prov_code to map based on pslm_prov; handle NaN (unsurveyed) - keep as separate
pak_prov["prov_group"] = pak_prov["pslm_prov"]
# Islamabad (dist 212) is in Punjab group already (pslm_prov 2) per map; good.
# For the unsurveyed areas, leave as NaN
prov_map = pak_prov.dissolve(by="prov_group", dropna=False).reset_index()
# attach share
prov_map["share"] = prov_map["prov_group"].map(prov_shares)
prov_map = prov_map.to_crs(epsg=32642)

# common color scale for both district and province
vmin = 0
vmax = max(dist["share"].max(), max(prov_shares.values()))
norm = plt.Normalize(vmin=vmin, vmax=vmax)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
# province
ax = axes[0]
ns_p = prov_map[prov_map["prov_group"].isna()]
sv_p = prov_map[prov_map["prov_group"].notna()]
ns_p.plot(ax=ax, color="#d9d9d9", edgecolor="#777777", linewidth=0.4, hatch="///")
sv_p.plot(column="share", ax=ax, cmap="YlOrRd", norm=norm, edgecolor="#444444", linewidth=0.5, legend=False)
# label provinces
for _, r in sv_p.iterrows():
    pt = r.geometry.representative_point()
    name = prov_names.get(int(r["prov_group"]), "")
    ax.annotate(f"{name}\n{r['share']:.1f}%", xy=(pt.x, pt.y), ha="center", fontsize=6, color="#222")
ax.set_title("Foreign remittance receipt by province, 2019–20\nShare of households receiving foreign remittances (%)", fontsize=9)
ax.set_axis_off()
ax.annotate("Projection: UTM Zone 42N (EPSG:32642)", xy=(0.01, 0.01), xycoords="axes fraction", fontsize=6)
ax.annotate("Source: PSLM 2019–20; boundaries: DVTE repo. Islamabad grouped with Punjab.", xy=(0.01, 0.03), xycoords="axes fraction", fontsize=5)
handles = [mpatches.Patch(facecolor="#d9d9d9", edgecolor="#777", hatch="///", label="Not surveyed (GB, AJK)")]
ax.legend(handles=handles, loc='lower left', fontsize=6)

# district
ax = axes[1]
ns.plot(ax=ax, color="#d9d9d9", edgecolor="#777777", linewidth=0.3, hatch="///")
surveyed.plot(column="share", ax=ax, cmap="YlOrRd", norm=norm, edgecolor="#666666", linewidth=0.2, legend=False)
add_small_markers(ax, plot)
ax.set_title("Foreign remittance receipt by district, 2019–20\nShare of households receiving foreign remittances (%)", fontsize=9)
ax.set_axis_off()
ax.annotate("Projection: UTM Zone 42N (EPSG:32642)", xy=(0.01, 0.01), xycoords="axes fraction", fontsize=6)
ax.annotate("Source: PSLM 2019–20; boundaries: DVTE repo. No-data in gray.", xy=(0.01, 0.03), xycoords="axes fraction", fontsize=5)
handles = [mpatches.Patch(facecolor="#d9d9d9", edgecolor="#777", hatch="///", label="Not surveyed")]
handles.append(plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='white', markeredgecolor='black', markersize=5, label='< 50 households'))
ax.legend(handles=handles, loc='lower left', fontsize=6)

sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=norm)
sm._A = []
cbar = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.05, pad=0.06, shrink=0.6)
cbar.set_label("Share of households receiving foreign remittances (%)")
fig.suptitle("Province vs district view (common color scale)\nSource: PSLM 2019–20 (hh_inc_remit_for > 0; missing excluded; weights: hhweight)", fontsize=10)
plt.tight_layout(rect=[0,0.06,1,0.95])
plt.savefig(os.path.join(OUT, "q3_province_vs_district.svg"), format="svg")
plt.close()
print("saved q3_province_vs_district.svg")

# Q4 focus district
print("\n=== Q4 ===")
focus = dist[dist["dist_code"] == 408].iloc[0]
fj_class_1based = int(focus["class_fj"]) + 1  # 0-based to 1=lowest
print(f"Focus district 408 Jaffarabad: share={focus['share']:.6f}%, n_hh={int(focus['n_hh'])}, n_valid={int(focus['n_valid'])}, n_pos={int(focus['n_pos'])}")
print(f"Fisher-Jenks class (1=lowest): {fj_class_1based}")
# which class label
print(f"FJ class range: {fj_labels[int(focus['class_fj'])]}")
print(f"Custom class: {int(focus['class_custom'])} ({custom_labels[int(focus['class_custom'])]})")

# Q5 redesign - dot plot of top/bottom and focus context, showing zeros and small-n
print("\n=== Q5 ===")
# redesign: horizontal dot plot for all districts, colored by <50, zeros distinguished, with province reference lines
d2 = dist.merge(codes[["dist_code","pslm_name"]], on="dist_code", how="left")
# attach prov
prov_map_d = hh[["dist_code","prov_code"]].drop_duplicates()
d2 = d2.merge(prov_map_d, on="dist_code", how="left")
d2["prov_name"] = d2["prov_code"].map(prov_names)
d2 = d2.sort_values(["share","n_hh"]).reset_index(drop=True)
d2["label"] = d2["pslm_name"]
d2["small"] = d2["n_hh"] < 50
d2["is_zero"] = d2["share"] == 0
d2["is_focus"] = d2["dist_code"] == 408

fig, ax = plt.subplots(figsize=(10, 14))
y = np.arange(len(d2))
colors = []
for _, r in d2.iterrows():
    if r["is_focus"]:
        colors.append("#d62728")
    elif r["small"]:
        colors.append("#ff7f0e")
    elif r["is_zero"]:
        colors.append("#999999")
    else:
        colors.append("#1f77b4")
ax.scatter(d2["share"], y, c=colors, s=12, zorder=3)
# province average lines
for p, name in prov_names.items():
    ax.axvline(prov_shares[p], color="#cccccc", linewidth=0.6, zorder=1)
# label focus and a few notable
for i, r in d2.iterrows():
    if r["is_focus"] or r["dist_code"] in [116, 136, 106, 212, 117, 118]: # notable examples
        ax.annotate(r["pslm_name"] + (" (focus)" if r["is_focus"] else ""), (r["share"], i), fontsize=5, xytext=(3,0), textcoords="offset points", va="center")
# legend
handles = [
    plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='#1f77b4', label='District (n>=50, share>0)', markersize=6),
    plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='#999999', label='District with share exactly 0 (n>=50)', markersize=6),
    plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='#ff7f0e', label='District with <50 households (unreliable)', markersize=6),
    plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='#d62728', label='Focus: Jaffarabad (408)', markersize=6),
    plt.Line2D([0],[0], color='#cccccc', linewidth=1, label='Provincial weighted averages'),
]
ax.legend(handles=handles, loc='lower right', fontsize=7)
ax.set_xlabel("Households receiving foreign remittances (%) — survey-weighted (hhweight)")
ax.set_title("Foreign remittance receipt across Pakistan's 126 PSLM districts, 2019–20\n(Redesign: dot plot shows exact shares, zeros, and small-sample districts; original choropleth hid these)\nSource: PSLM 2019–20 microdata (hh_inc_remit_for>0; missing excluded). Projection: n/a (non-map).")
ax.set_yticks([])
ax.set_ylabel("Districts (sorted by share)")
ax.grid(axis='x', alpha=0.2)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "q5_redesign_dotplot.svg"), format="svg")
plt.close()
print("saved q5_redesign_dotplot.svg")

# save numbers
with open(os.path.join(OUT, "..", "code", "a4_numbers.txt"), "w", encoding="utf-8") as f:
    f.write("A4 numbers\n")
    f.write(f"Map units with value: {n_map_value}\n")
    f.write(f"Districts <50 hh: {n_lt50}\n")
    f.write(f"Districts share exactly zero: {n_zero}\n")
    f.write(f"Quantile breaks: {list(q.bins)}\n")
    f.write(f"FJ breaks: {list(fj.bins)}\n")
    f.write(f"Custom breaks: {[0.0]+list(fj_nz.bins)}\n")
    for p, name in prov_names.items():
        f.write(f"Province {name}: {prov_shares[p]:.6f}\n")
    f.write(f"Focus 408 share: {focus['share']:.6f}, n_hh: {int(focus['n_hh'])}, n_valid: {int(focus['n_valid'])}, FJ class 1-based: {fj_class_1based}\n")
print("saved numbers")
