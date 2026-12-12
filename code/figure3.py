
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.hp_filter import hpfilter

# --------------------------------------------------
# 1. LOAD DATA DIRECTLY FROM SOURCE
# --------------------------------------------------

DATA_URL = (
    "https://raw.githubusercontent.com/rafi-amiruddin/"
    "DVTE/main/data/mpd2023.csv"
)

df = pd.read_csv(DATA_URL)

# --------------------------------------------------
# 2. SELECT CAMBODIA (1950–2022)
# --------------------------------------------------

df["year"] = pd.to_numeric(df["year"], errors="coerce")

cambodia = df[
    (df["countrycode"] == "KHM") &
    (df["year"] >= 1950) &
    (df["year"] <= 2022)
].copy()

cambodia = cambodia.sort_values("year")

# Correct GDP per capita column in this dataset is gdppc
cambodia["gdppc"] = pd.to_numeric(
    cambodia["gdppc"],
    errors="coerce"
)

cambodia = cambodia.dropna(
    subset=["year", "gdppc"]
).copy()

cambodia = cambodia[
    cambodia["gdppc"] > 0
].copy()

if cambodia.empty:
    raise ValueError("No valid Cambodia GDP data found.")

# Check observations
print("Cambodia observations:", len(cambodia))
print(
    "Year range:",
    int(cambodia["year"].min()),
    "to",
    int(cambodia["year"].max())
)

# --------------------------------------------------
# 3. CALCULATE GDP SERIES
# --------------------------------------------------

# Natural logarithm of GDP per capita
cambodia["log_gdppc"] = np.log(cambodia["gdppc"])

# GDP index (1950 = 100)
base_data = cambodia.loc[
    cambodia["year"] == 1950,
    "gdppc"
]

if base_data.empty:
    raise ValueError("1950 GDP observation is missing.")

base_gdp = base_data.iloc[0]

cambodia["gdp_index"] = (
    cambodia["gdppc"] / base_gdp
) * 100

# Five-year centered moving average
cambodia["ma5"] = (
    cambodia["log_gdppc"]
    .rolling(window=5, center=True)
    .mean()
)

# Hodrick-Prescott trend (annual lambda = 100)
cycle, trend = hpfilter(
    cambodia["log_gdppc"],
    lamb=100
)

cambodia["hp_trend"] = trend

# --------------------------------------------------
# 4. CALCULATE ANNUAL AVERAGE GDP GROWTH
# --------------------------------------------------

first_row = cambodia.iloc[0]
last_row = cambodia.iloc[-1]

years_difference = (
    last_row["year"] - first_row["year"]
)

annual_growth = (
    (last_row["gdppc"] / first_row["gdppc"])
    ** (1 / years_difference) - 1
) * 100

print("\nCambodia GDP per Capita Results")
print("--------------------------------")
print("First year:", int(first_row["year"]))
print("Last year:", int(last_row["year"]))
print("GDP per capita in 1950:", round(first_row["gdppc"], 2))
print("GDP per capita in 2022:", round(last_row["gdppc"], 2))
print("Annual average growth:", round(annual_growth, 2), "%")

# --------------------------------------------------
# 5. CREATE FOUR-PANEL FIGURE
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 10)
)

# Panel A: GDP per capita (linear scale)
axes[0, 0].plot(
    cambodia["year"],
    cambodia["gdppc"],
    color="steelblue",
    linewidth=2
)

axes[0, 0].set_title(
    "A. GDP per Capita (Linear Scale)",
    fontweight="bold"
)

axes[0, 0].set_xlabel("Year")
axes[0, 0].set_ylabel("GDP per Capita")

# Panel B: GDP per capita (log scale)
axes[0, 1].plot(
    cambodia["year"],
    cambodia["gdppc"],
    color="darkgreen",
    linewidth=2
)

axes[0, 1].set_yscale("log")

axes[0, 1].set_title(
    "B. GDP per Capita (Log Scale)",
    fontweight="bold"
)

axes[0, 1].set_xlabel("Year")
axes[0, 1].set_ylabel("GDP per Capita (Log Scale)")

# Panel C: GDP index (1950 = 100)
axes[1, 0].plot(
    cambodia["year"],
    cambodia["gdp_index"],
    color="purple",
    linewidth=2
)

axes[1, 0].axhline(
    100,
    color="grey",
    linestyle="--",
    linewidth=1
)

axes[1, 0].set_title(
    "C. GDP per Capita Index (1950 = 100)",
    fontweight="bold"
)

axes[1, 0].set_xlabel("Year")
axes[1, 0].set_ylabel("GDP Index")

# Panel D: Log GDP, moving average and HP trend
axes[1, 1].plot(
    cambodia["year"],
    cambodia["log_gdppc"],
    color="lightgrey",
    linewidth=1.2,
    label="Log GDP per Capita"
)

axes[1, 1].plot(
    cambodia["year"],
    cambodia["ma5"],
    color="orange",
    linewidth=2,
    label="5-Year Moving Average"
)

axes[1, 1].plot(
    cambodia["year"],
    cambodia["hp_trend"],
    color="green",
    linewidth=2,
    label="HP Trend (lambda = 100)"
)

axes[1, 1].set_title(
    "D. Log GDP and Trend Components",
    fontweight="bold"
)

axes[1, 1].set_xlabel("Year")
axes[1, 1].set_ylabel("Log GDP per Capita")

axes[1, 1].legend(
    fontsize=8,
    frameon=False
)

# --------------------------------------------------
# 6. FINAL FORMATTING
# --------------------------------------------------

fig.suptitle(
    "Cambodia: GDP per Capita Trends (1950–2022)",
    fontsize=16,
    fontweight="bold"
)

for ax in axes.flatten():
    ax.grid(
        linestyle="--",
        alpha=0.3
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)

# --------------------------------------------------
# 7. SAVE FIGURE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = BASE_DIR / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

output_file = FIGURES_DIR / "Figure3_Cambodia_GDP.svg"

plt.savefig(
    output_file,
    format="svg",
    bbox_inches="tight"
)

plt.show()

print("\nFigure 3 created successfully!")
print("Saved at:", output_file)

