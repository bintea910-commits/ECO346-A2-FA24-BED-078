
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Read WDI data directly from GitHub
# --------------------------------------------------

url = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/wdi_multi.csv"

df = pd.read_csv(url)
df["year"] = pd.to_numeric(df["year"], errors="coerce")

indicators = [
    "gdppc_ppp",
    "life_exp",
    "u5mr",
    "ter_gross",
    "internet",
    "lfp_female"
]

# --------------------------------------------------
# 2. Get latest non-missing values from 2019-2024
# --------------------------------------------------

recent = df[df["year"].between(2019, 2024)].copy()

latest_data = None

for indicator in indicators:

    temp = recent[
        ["iso3", "year", indicator]
    ].dropna(subset=[indicator])

    temp = temp.sort_values("year")
    temp = temp.drop_duplicates("iso3", keep="last")

    temp = temp[["iso3", indicator]]

    if latest_data is None:
        latest_data = temp
    else:
        latest_data = latest_data.merge(
            temp,
            on="iso3",
            how="inner"
        )

# Keep countries with complete data for all six indicators
q1_data = latest_data.dropna(
    subset=indicators
).copy()

print("Complete countries:", len(q1_data))

if len(q1_data) != 137:
    print("Warning: Expected 137 complete countries.")

# --------------------------------------------------
# 3. Validate data
# --------------------------------------------------

if (q1_data["gdppc_ppp"] <= 0).any():
    raise ValueError("GDP per capita must be positive.")

if (q1_data["u5mr"] < 0).any():
    raise ValueError("Under-5 mortality cannot be negative.")

# --------------------------------------------------
# 4. Calculate scores using FIXED benchmarks
#    All scores are between 0 and 1
# --------------------------------------------------

# GDP per capita: logarithmic scale
q1_data["score_gdp"] = (
    (np.log(q1_data["gdppc_ppp"]) - np.log(100))
    / (np.log(75000) - np.log(100))
).clip(0, 1)

# Life expectancy
q1_data["score_life"] = (
    (q1_data["life_exp"] - 20) / (85 - 20)
).clip(0, 1)

# Under-5 mortality: reversed because lower is better
q1_data["score_u5mr"] = (
    (200 - q1_data["u5mr"]) / 200
).clip(0, 1)

# Tertiary education
q1_data["score_ter"] = (
    q1_data["ter_gross"] / 100
).clip(0, 1)

# Internet use
q1_data["score_internet"] = (
    q1_data["internet"] / 100
).clip(0, 1)

# Female labour force participation
q1_data["score_female"] = (
    q1_data["lfp_female"] / 100
).clip(0, 1)

# --------------------------------------------------
# 5. Select the six assigned countries
# --------------------------------------------------

assigned_countries = [
    "CAN",
    "TUR",
    "VNM",
    "KHM",
    "EGY",
    "PAK"
]

profile_data = q1_data[
    q1_data["iso3"].isin(assigned_countries)
].copy()

# Keep the required country order
profile_data["iso3"] = pd.Categorical(
    profile_data["iso3"],
    categories=assigned_countries,
    ordered=True
)

profile_data = profile_data.sort_values("iso3")

if len(profile_data) != 6:
    raise ValueError(
        "Not all six assigned countries were found."
    )

print("\nCountries included:")
print(profile_data["iso3"].astype(str).tolist())

# --------------------------------------------------
# 6. Prepare profile scores
# --------------------------------------------------

score_columns = [
    "score_gdp",
    "score_life",
    "score_u5mr",
    "score_ter",
    "score_internet",
    "score_female"
]

score_labels = [
    "GDP per capita",
    "Life expectancy",
    "Under-5 mortality",
    "Tertiary education",
    "Internet use",
    "Female labour force"
]

# --------------------------------------------------
# 7. Create Figure 2b: Small multiples
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 9)
)

axes = axes.flatten()

for i, (_, row) in enumerate(profile_data.iterrows()):

    country = str(row["iso3"])

    values = [
        row[column]
        for column in score_columns
    ]

    # Highlight Cambodia
    if country == "KHM":
        bar_color = "red"
    else:
        bar_color = "grey"

    axes[i].barh(
        score_labels,
        values,
        color=bar_color,
        alpha=0.85
    )

    axes[i].set_title(
        country,
        fontsize=13,
        fontweight="bold"
    )

    axes[i].set_xlim(0, 1)

    axes[i].set_xlabel("Fixed benchmark score")

    axes[i].grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    axes[i].invert_yaxis()

# Overall title
fig.suptitle(
    "Figure 2b: Development Profiles of Six Assigned Countries",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

# --------------------------------------------------
# 8. Save SVG in figures folder
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent.parent

figures_folder = project_folder / "figures"
figures_folder.mkdir(exist_ok=True)

output_path = figures_folder / "Figure2b_Profiles.svg"

plt.savefig(
    output_path,
    format="svg",
    bbox_inches="tight"
)

print("\nFigure 2b created successfully!")
print("Saved at:", output_path)

plt.show()
