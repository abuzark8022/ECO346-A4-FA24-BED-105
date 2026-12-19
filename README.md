# ECO346 Assignment 4 — Section B (FA24-BED-105)

**Student:** FA24-BED-105 (d3 = ((105-1) mod 126) + 1 = 105)  
**Focus district (row 105 of `pslm2019_district_codes.csv`):** Jaffarabad (dist_code 408, Balochistan; n_households in code list = 79)  
**Language:** Python (`code/a4.py`)  
**Data (read directly from course repo):** `geo/pak_districts_pslm2019.gpkg`, `pslm_hh_subset.csv`, `geo/pslm2019_district_codes.csv`.

## How to run
```bash
pip install pandas geopandas matplotlib pyogrio mapclassify shapely pyproj
python code/a4.py
```
Outputs figures to `figures/` and prints the numbers reported below.

**Definition (used throughout):** A household receives foreign remittances if `hh_inc_remit_for > 0`. Households with a missing value are left out of every share. Weights: `hhweight`.

## Q1. District shares and the join

Computed the survey-weighted share of households receiving foreign remittances and the household count per district (126 PSLM districts), then joined to the district map on `dist_code`.

- **Map units receiving a value:** 126 (all surveyed PSLM districts matched).
- **Districts with fewer than 50 households:** 7  
  (Awaran 401, n=46, share=0; Duki 405, n=37, share=0; Gwadar 406, n=49, share=0; Kohlu 415, n=44, share=0; Lasbela 416, n=43, share=0; Shaheed Sikandar Abad 427, n=37, share=0; Sherani 428, n=26, share=0).
- **Districts with a share of exactly zero:** 43.

(7 map units have no value by design: Gilgit-Baltistan, Azad Jammu & Kashmir, and the 5 unsurveyed Balochistan districts — Panjgur, Jhal Magsi, Chagai, Zhob, Musakhel — shown as “not surveyed”.)

## Q2. When quantiles break down

### Q2.1 Five-class quantiles
- **Quantile break values (upper bounds, %):** [0.0000, 0.7712, 3.6191, 9.5697, 37.6833].
- **Class counts:** [43, 8, 25, 25, 25].
- **What goes wrong & why:** 43 districts (34%) have a share of exactly 0, but a 5-class quantile scheme must put ~25 observations per class. The pile-up of zeros forces the lowest quantile cut at 0 and spills zeros across the class boundary, so “zero” districts cannot be separated cleanly from small-positive districts; the bottom classes become arbitrary/degenerate rather than meaningful groups.

### Q2.2 Two maps (same palette)
See `figures/q2_classification_comparison.svg` (left = custom; right = Fisher–Jenks). GB, AJK and the 5 unsurveyed Balochistan districts are gray, labeled “not surveyed”. Districts with <50 households are marked with a white dot.

- **Custom classification (handles zeros):** 0 as its own class, then 4 Fisher–Jenks classes on the nonzero districts (5 classes total).  
  Breaks (upper bounds, %): **[0.00, 4.16, 10.58, 21.32, 37.68]**.  
  Classes: 0 (no surveyed HH receives foreign remittances); >0–4.16; 4.16–10.58; 10.58–21.32; 21.32–37.68.
- **Fisher–Jenks (k=5):** breaks (upper bounds, %): **[2.75, 8.39, 15.84, 25.89, 37.68]**.  
  Classes: 0.00–2.75; 2.75–8.39; 8.39–15.84; 15.84–25.89; 25.89–37.68. (Stata equivalent: `levels(5, kmeans)`; computed here with Fisher–Jenks natural breaks.)

### Q2.3 Defense of custom classification (≤80 words)
The custom scheme gives “exactly zero” its own class, so districts with no surveyed foreign-remittance recipients are honestly distinguished from districts with small positive shares (0–2.75%), which Fisher–Jenks lumps together in its bottom class. Fisher–Jenks minimizes within-class variance but ignores the substantive meaning of zero and the small-sample (<50 HH) districts; it still mixes true zeros with low positives. The custom map therefore separates “none observed” from “some observed” while preserving data-driven breaks above zero.

## Q3. Province against district

### Q3.1 Provincial weighted shares (from household file; Islamabad grouped with Punjab)
| Province | Share (%) |
|----------|----------:|
| Khyber Pakhtunkhwa | 12.7 |
| Punjab (incl. Islamabad) | 5.6 |
| Sindh | 0.3 |
| Balochistan | 0.4 |

### Q3.2 Map
See `figures/q3_province_vs_district.svg` (province left, district right, one common color scale).

### Q3.3 Interpretation (≤80 words)
The province map hides massive within-province variation. KP’s 12.7% average masks districts like Upper Dir (33.6%) and Buner/Swabi (≈25–31%) alongside near-zero districts. Punjab’s 5.6% masks high-remittance pockets (e.g., Rawalpindi 26.7%, Gujarat 19.9%, Sialkot 14.1%) against many low/zero districts. Most starkly, Balochistan’s 0.4% average misrepresents Gwadar (12.8%, but <50 HH, so unreliable) and also hides that most surveyed Baloch districts are exactly zero—averaging erases both hotspots and data-quality limits.

## Q4. Your focus district (Jaffarabad, 408)

### Q4.1 Numbers
- **Share:** 0.0000% (0.0%).
- **Number of households in file:** 79 (79 valid/non-missing for this indicator; 0 positive).
- **Fisher–Jenks class (1 = lowest):** **1** (class range 0.00–2.75%).

### Q4.2 Interpretation (≤80 words)
A district share of zero does **not** prove no household there receives money from abroad; it means none of the surveyed households reported `hh_inc_remit_for > 0`. This is a sample estimate, not a census. For Jaffarabad (79 households, none positive), the true rate could still be small but nonzero—sampling variability and underreporting can yield zeros. The result indicates foreign remittances are rare/undetected in the sample, but it cannot establish complete absence in the district.

## Q5. Critique and redesign

### Three weaknesses of the Fisher–Jenks map (Ch.7 checklist)
1. **Classification hides a substantive boundary (classification/sample):** Fisher–Jenks collapses 43 true-zero districts together with small-positive districts into the 0.00–2.75% class, so “no observed remittances” is indistinguishable from “some.”
2. **Ignores sample-size reliability (sample sizes):** Seven districts have <50 households (e.g., Sherani n=26, Duki/Shaheed Sikandar Abad n=37), yet their shares are colored with the same visual authority as large-sample districts (e.g., Lahore n=656), risking over-interpretation of noisy estimates.
3. **Choropleth emphasizes area over people and masks magnitudes:** Large, sparsely populated Baloch districts dominate visually while small high-remittance districts shrink; the classed colors also hide exact values and within-class variation.

### Redesign
See `figures/q5_redesign_dotplot.svg` — a sorted dot plot of all 126 district shares (exact %), with zeros, <50-HH districts, and the focus district distinctly marked and provincial averages shown as reference lines.

**Explanation (≤150 words):** The dot plot shows each district’s exact survey-weighted share (not a coarse class), so within-class differences hidden by Fisher–Jenks become visible. It separates true zeros (gray) from positive values and flags the seven <50-household districts (orange), making sample unreliability explicit instead of invisible. Jaffarabad (focus, red) is seen in context: a true zero among many, but based on 79 households. Provincial average lines reveal within-province spread that both the province and district choropleths obscure. What it gives up: geographic location and adjacency—you can no longer see where high-remittance districts cluster spatially (e.g., KP/north-Punjab corridor) or read regional patterns at a glance, which the choropleth communicates well.
