
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. LOAD DATA DIRECTLY FROM THE SOURCE
# --------------------------------------------------

DATA_URL = (
    "https://raw.githubusercontent.com/rafi-amiruddin/"
    "DVTE/main/data/wdi_multi.csv"
)

df = pd.read_csv(DATA_URL)

# Indicators used for complete-case sample selection (8)
all_indicators = [
    "gdppc_ppp",
    "life_exp",
    "u5mr",
    "ter_gross",
    "internet",
    "lfp_female",
    "fertility",
    "urban"
]

# Indicators used to calculate the three scores (6)
score_indicators = [
    "gdppc_ppp",
    "life_exp",
    "u5mr",
    "ter_gross",
    "internet",
    "lfp_female"
]

# Check that required columns exist
required_columns = ["iso3", "year"] + all_indicators
missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

# Keep the required period
df["year"] = pd.to_numeric(df["year"], errors="coerce")

df = df[
    (df["year"] >= 2019) &
    (df["year"] <= 2024)
].copy()

# --------------------------------------------------
# 2. SELECT LATEST NON-MISSING VALUE FOR EACH INDICATOR
# --------------------------------------------------

latest_data = None

for indicator in all_indicators:

    temp = df[
        ["iso3", "year", indicator]
    ].dropna(subset=[indicator]).copy()

    # Select the latest available non-missing observation
    temp = (
        temp.sort_values("year")
        .drop_duplicates(subset="iso3", keep="last")
    )

    temp = temp[["iso3", indicator]]

    if latest_data is None:
        latest_data = temp
    else:
        latest_data = latest_data.merge(
            temp,
            on="iso3",
            how="inner"
        )

# Complete-case sample using ALL EIGHT indicators
q1_data = latest_data.dropna(
    subset=all_indicators
).copy()

print("Complete-case countries:", len(q1_data))

if len(q1_data) != 137:
    print(
        "WARNING: Expected 137 countries. "
        "Please check the data source and filtering."
    )

# --------------------------------------------------
# 3. CALCULATE SIX FIXED-GOALPOST SCORES
# --------------------------------------------------

# GDP per capita: logarithmic goalposts (100 to 75,000)
q1_data["score_gdp"] = (
    (np.log(q1_data["gdppc_ppp"]) - np.log(100)) /
    (np.log(75000) - np.log(100))
).clip(0, 1)

# Life expectancy: 20 to 85 years
q1_data["score_life"] = (
    (q1_data["life_exp"] - 20) / (85 - 20)
).clip(0, 1)

# Under-five mortality: reverse scale (200 to 0)
q1_data["score_u5mr"] = (
    (200 - q1_data["u5mr"]) / 200
).clip(0, 1)

# Tertiary gross enrolment: 0 to 100
q1_data["score_ter"] = (
    q1_data["ter_gross"] / 100
).clip(0, 1)

# Internet use: 0 to 100
q1_data["score_internet"] = (
    q1_data["internet"] / 100
).clip(0, 1)

# Female labour force participation: 0 to 100
q1_data["score_female"] = (
    q1_data["lfp_female"] / 100
).clip(0, 1)

# --------------------------------------------------
# 4. CALCULATE I1, I2 AND I3
# --------------------------------------------------

# I1: Arithmetic mean of the first five indicators
q1_data["I1"] = q1_data[
    [
        "score_gdp",
        "score_life",
        "score_u5mr",
        "score_ter",
        "score_internet"
    ]
].mean(axis=1)

# I2: Geometric mean of the first five indicators
# Small positive value avoids log(0)
first_five_scores = q1_data[
    [
        "score_gdp",
        "score_life",
        "score_u5mr",
        "score_ter",
        "score_internet"
    ]
].clip(lower=1e-10)

q1_data["I2"] = np.exp(
    np.log(first_five_scores).mean(axis=1)
)

# I3: Arithmetic mean of all six indicators
q1_data["I3"] = q1_data[
    [
        "score_gdp",
        "score_life",
        "score_u5mr",
        "score_ter",
        "score_internet",
        "score_female"
    ]
].mean(axis=1)

# --------------------------------------------------
# 5. CALCULATE RANKS AMONG COMPLETE-CASE COUNTRIES
# --------------------------------------------------

q1_data["I1_rank"] = q1_data["I1"].rank(
    ascending=False,
    method="min"
).astype(int)

q1_data["I2_rank"] = q1_data["I2"].rank(
    ascending=False,
    method="min"
).astype(int)

q1_data["I3_rank"] = q1_data["I3"].rank(
    ascending=False,
    method="min"
).astype(int)

# --------------------------------------------------
# 6. SELECT THE SIX ASSIGNED COUNTRIES
# --------------------------------------------------

assigned_countries = {
    "KHM": "Cambodia",
    "TUR": "Türkiye",
    "CAN": "Canada",
    "EGY": "Egypt",
    "VNM": "Viet Nam",
    "PAK": "Pakistan"
}

plot_data = q1_data[
    q1_data["iso3"].isin(assigned_countries.keys())
].copy()

plot_data["country_name"] = plot_data["iso3"].map(
    assigned_countries
)

# Print ranks for README
print("\nRanks of the six assigned countries:")
print(
    plot_data[
        ["iso3", "I1_rank", "I2_rank", "I3_rank"]
    ].sort_values("iso3").to_string(index=False)
)

# Check that all six countries are present
missing_countries = (
    set(assigned_countries.keys()) -
    set(plot_data["iso3"])
)

if missing_countries:
    raise ValueError(
        f"These assigned countries are missing: {missing_countries}"
    )

# --------------------------------------------------
# 7. CREATE FIGURE 1: SLOPEGRAPH
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(10, 7))

x_positions = [0, 1, 2]
rank_columns = ["I1_rank", "I2_rank", "I3_rank"]
x_labels = ["I1", "I2", "I3"]

# Plot the five non-highlighted countries first
for _, row in plot_data.iterrows():

    country = row["iso3"]

    if country == "KHM":
        continue

    ranks = [row[col] for col in rank_columns]

    ax.plot(
        x_positions,
        ranks,
        color="grey",
        linewidth=1.8,
        alpha=0.75,
        marker="o",
        markersize=6
    )

    ax.text(
        2.08,
        row["I3_rank"],
        country,
        va="center",
        fontsize=10,
        color="grey"
    )

# Highlight Cambodia
cambodia = plot_data[
    plot_data["iso3"] == "KHM"
].iloc[0]

cambodia_ranks = [
    cambodia[col] for col in rank_columns
]

ax.plot(
    x_positions,
    cambodia_ranks,
    color="red",
    linewidth=3,
    marker="o",
    markersize=9,
    label="Cambodia"
)

ax.text(
    2.08,
    cambodia["I3_rank"],
    "KHM (Cambodia)",
    va="center",
    fontsize=11,
    color="red",
    fontweight="bold"
)

# Axis formatting
ax.set_xticks(x_positions)
ax.set_xticklabels(x_labels, fontsize=12)

ax.set_ylabel(
    "Country Rank (1 = Highest)",
    fontsize=12
)

ax.set_title(
    "Cambodia's Development Index Ranks",
    fontsize=15,
    fontweight="bold",
    pad=15
)

# Rank 1 at the top
ax.invert_yaxis()

ax.set_ylim(len(q1_data) + 2, 0)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)

ax.legend(
    loc="best",
    frameon=False
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

# --------------------------------------------------
# 8. SAVE FIGURE IN THE FIGURES FOLDER
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_file = FIGURES_DIR / "Figure1_Slopegraph.svg"

plt.savefig(
    output_file,
    format="svg",
    bbox_inches="tight"
)

plt.show()

print("\nFigure 1 created successfully!")
print("Saved at:", output_file)

