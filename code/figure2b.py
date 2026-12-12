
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

# Eight indicators for complete-case sample selection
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

# Six indicators used for scoring
score_indicators = [
    "gdppc_ppp",
    "life_exp",
    "u5mr",
    "ter_gross",
    "internet",
    "lfp_female"
]

# Check required columns
required_columns = ["iso3", "year"] + all_indicators

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

# Keep observations from 2019 to 2024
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

# Complete-case sample based on all eight indicators
q1_data = latest_data.dropna(
    subset=all_indicators
).copy()

print("Complete-case countries:", len(q1_data))

if len(q1_data) != 137:
    print(
        "WARNING: Expected 137 countries. "
        "Check the data source and filtering."
    )

# --------------------------------------------------
# 3. CALCULATE SIX FIXED-GOALPOST SCORES
# --------------------------------------------------

# GDP per capita: logarithmic goalposts
q1_data["score_gdp"] = (
    (np.log(q1_data["gdppc_ppp"]) - np.log(100)) /
    (np.log(75000) - np.log(100))
).clip(0, 1)

# Life expectancy: 20 to 85
q1_data["score_life"] = (
    (q1_data["life_exp"] - 20) / (85 - 20)
).clip(0, 1)

# Under-five mortality: reverse scale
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
# 4. SELECT THE SIX ASSIGNED COUNTRIES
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

missing_countries = (
    set(assigned_countries.keys()) -
    set(plot_data["iso3"])
)

if missing_countries:
    raise ValueError(
        f"Missing assigned countries: {missing_countries}"
    )

print("\nCountries included in Figure 2b:")
print(
    plot_data[
        ["iso3", "country_name"]
    ].sort_values("iso3").to_string(index=False)
)

# --------------------------------------------------
# 5. PREPARE PROFILE SCORES
# --------------------------------------------------

score_columns = [
    "score_gdp",
    "score_life",
    "score_u5mr",
    "score_ter",
    "score_internet",
    "score_female"
]

indicator_labels = [
    "GDP per capita",
    "Life expectancy",
    "Under-5 survival",
    "Tertiary enrolment",
    "Internet use",
    "Female labour force"
]

# --------------------------------------------------
# 6. CREATE FIGURE 2b: COUNTRY PROFILES
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 9),
    sharex=True
)

axes = axes.flatten()

# Consistent country order
country_order = [
    "CAN",
    "TUR",
    "VNM",
    "KHM",
    "EGY",
    "PAK"
]

for ax, country_code in zip(axes, country_order):

    row = plot_data[
        plot_data["iso3"] == country_code
    ].iloc[0]

    values = row[score_columns].to_numpy(dtype=float)

    # Cambodia highlighted in red
    if country_code == "KHM":
        bar_color = "red"
        title_color = "red"
    else:
        bar_color = "grey"
        title_color = "black"

    y_positions = np.arange(len(indicator_labels))

    ax.barh(
        y_positions,
        values,
        color=bar_color,
        alpha=0.8,
        height=0.65
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(indicator_labels, fontsize=9)

    ax.invert_yaxis()

    ax.set_xlim(0, 1)

    ax.set_title(
        f"{row['country_name']} ({country_code})",
        fontsize=12,
        fontweight="bold",
        color=title_color
    )

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel("Normalized score (0–1)", fontsize=9)

fig.suptitle(
    "Development Indicator Profiles of Six Assigned Countries",
    fontsize=16,
    fontweight="bold",
    y=1.02
)

plt.tight_layout()

# --------------------------------------------------
# 7. SAVE FIGURE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = BASE_DIR / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_file = FIGURES_DIR / "Figure2b_Profiles.svg"

plt.savefig(
    output_file,
    format="svg",
    bbox_inches="tight"
)

plt.show()

print("\nFigure 2b created successfully!")
print("Saved at:", output_file)
