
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
# 2. Latest non-missing value for each indicator
#    during 2019-2024
# --------------------------------------------------

recent = df[df["year"].between(2019, 2024)].copy()

latest_data = None

for indicator in indicators:
    temp = recent[["iso3", "country", "year", indicator]].dropna(
        subset=[indicator]
    )

    temp = temp.sort_values("year")
    temp = temp.drop_duplicates("iso3", keep="last")

    temp = temp[["iso3", indicator]]

    if latest_data is None:
        latest_data = temp
    else:
        latest_data = latest_data.merge(temp, on="iso3", how="inner")

q1_data = latest_data.dropna(subset=indicators).copy()

print("Complete countries:", len(q1_data))

# --------------------------------------------------
# 3. Fixed benchmark scores (0 to 1)
# --------------------------------------------------

if (q1_data["gdppc_ppp"] <= 0).any():
    raise ValueError("GDP per capita must be positive.")

if (q1_data["u5mr"] < 0).any():
    raise ValueError("Under-5 mortality cannot be negative.")

q1_data["score_gdp"] = (
    (np.log(q1_data["gdppc_ppp"]) - np.log(100))
    / (np.log(75000) - np.log(100))
).clip(0, 1)

q1_data["score_life"] = (
    (q1_data["life_exp"] - 20) / (85 - 20)
).clip(0, 1)

q1_data["score_u5mr"] = (
    (200 - q1_data["u5mr"]) / 200
).clip(0, 1)

q1_data["score_ter"] = (
    q1_data["ter_gross"] / 100
).clip(0, 1)

q1_data["score_internet"] = (
    q1_data["internet"] / 100
).clip(0, 1)

q1_data["score_female"] = (
    q1_data["lfp_female"] / 100
).clip(0, 1)

# --------------------------------------------------
# 4. Calculate the three composite indices
# --------------------------------------------------

first_five = [
    "score_gdp",
    "score_life",
    "score_u5mr",
    "score_ter",
    "score_internet"
]

all_six = first_five + ["score_female"]

# I1: Arithmetic mean of first five indicators
q1_data["I1"] = q1_data[first_five].mean(axis=1)

# I2: Geometric mean of first five indicators
q1_data["I2"] = np.prod(
    q1_data[first_five].to_numpy(),
    axis=1
) ** (1 / 5)

# I3: Arithmetic mean of all six indicators
q1_data["I3"] = q1_data[all_six].mean(axis=1)

# --------------------------------------------------
# 5. Rank all complete countries
#    Rank 1 = highest score
# --------------------------------------------------

for index in ["I1", "I2", "I3"]:
    q1_data[index + "_rank"] = (
        q1_data[index]
        .rank(ascending=False, method="min")
        .astype(int)
    )

# Print assigned-country rankings
assigned_countries = ["CAN", "TUR", "VNM", "KHM", "EGY", "PAK"]

ranking_table = q1_data[
    q1_data["iso3"].isin(assigned_countries)
][["iso3", "I1_rank", "I2_rank", "I3_rank"]]

print("\nUpdated rankings:")
print(ranking_table.sort_values("iso3").to_string(index=False))

# --------------------------------------------------
# 6. Prepare Figure 1
# --------------------------------------------------

data = {}

for _, row in ranking_table.iterrows():
    data[row["iso3"]] = [
        row["I1_rank"],
        row["I2_rank"],
        row["I3_rank"]
    ]

indices = ["I1", "I2", "I3"]

fig, ax = plt.subplots(figsize=(10, 6))

for country, values in data.items():

    if country == "KHM":
        ax.plot(
            indices, values,
            marker="o",
            markersize=8,
            linewidth=3,
            label=country,
            color="red",
            zorder=5
        )
    else:
        ax.plot(
            indices, values,
            marker="o",
            markersize=6,
            linewidth=1.5,
            label=country,
            color="grey",
            alpha=0.7
        )

ax.set_ylim(137, 1)
ax.set_ylabel("World Rank (1 = Highest)")
ax.set_xlabel("Composite Index")
ax.set_title(
    "Figure 1: Rankings of Six Countries Across Three Indices"
)

ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(title="Country", loc="upper left", bbox_to_anchor=(1, 1))

plt.tight_layout()

# --------------------------------------------------
# 7. Save SVG in the figures folder
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent.parent
figures_folder = project_folder / "figures"
figures_folder.mkdir(exist_ok=True)

output_path = figures_folder / "Figure1_Slopegraph.svg"

plt.savefig(output_path, format="svg", bbox_inches="tight")

print("\nFigure 1 created successfully!")
print("Saved at:", output_path)

plt.show()
