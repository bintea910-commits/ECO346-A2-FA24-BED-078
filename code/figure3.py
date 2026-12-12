
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from statsmodels.tsa.filters.hp_filter import hpfilter

# --------------------------------------------------
# 1. Read Maddison Project Database directly
# --------------------------------------------------

url = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/mpd2023.csv"

df = pd.read_csv(url)

# --------------------------------------------------
# 2. Select Cambodia, 1950-2022
# --------------------------------------------------

cambodia = df[
    (df["countrycode"] == "KHM") &
    (df["year"].between(1950, 2022))
].copy()

cambodia = cambodia.sort_values("year").reset_index(drop=True)

# Check data
print("Cambodia observations:", len(cambodia))
print("First year:", cambodia["year"].min())
print("Last year:", cambodia["year"].max())
print("Missing GDP values:", cambodia["gdppc"].isna().sum())

if len(cambodia) != 73:
    raise ValueError("Expected 73 observations for 1950-2022.")

if cambodia["gdppc"].isna().any():
    raise ValueError("Missing GDP per capita values found.")

if (cambodia["gdppc"] <= 0).any():
    raise ValueError("GDP per capita must be positive.")

# --------------------------------------------------
# 3. Calculate required variables
# --------------------------------------------------

# Natural logarithm of GDP per capita
cambodia["log_gdp"] = np.log(cambodia["gdppc"])

# GDP per capita index (1950 = 100)
base_gdp = cambodia.loc[0, "gdppc"]

cambodia["gdp_index"] = (
    cambodia["gdppc"] / base_gdp
) * 100

# Centered 5-year moving average of log GDP
cambodia["moving_average"] = (
    cambodia["log_gdp"]
    .rolling(window=5, center=True)
    .mean()
)

# Hodrick-Prescott trend
cycle, trend = hpfilter(
    cambodia["log_gdp"],
    lamb=100
)

cambodia["hp_trend"] = trend

# --------------------------------------------------
# 4. Create four-panel figure
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10)
)

years = cambodia["year"]

# --------------------------------------------------
# Panel A: GDP per capita (Linear scale)
# --------------------------------------------------

axes[0, 0].plot(
    years,
    cambodia["gdppc"],
    linewidth=2
)

axes[0, 0].set_title(
    "Panel A: GDP per Capita (Linear Scale)"
)

axes[0, 0].set_xlabel("Year")
axes[0, 0].set_ylabel("GDP per Capita")
axes[0, 0].grid(alpha=0.3)

# --------------------------------------------------
# Panel B: GDP per capita (Log scale)
# --------------------------------------------------

axes[0, 1].plot(
    years,
    cambodia["gdppc"],
    linewidth=2
)

axes[0, 1].set_yscale("log")

axes[0, 1].set_title(
    "Panel B: GDP per Capita (Log Scale)"
)

axes[0, 1].set_xlabel("Year")
axes[0, 1].set_ylabel("GDP per Capita (Log Scale)")
axes[0, 1].grid(alpha=0.3)

# --------------------------------------------------
# Panel C: GDP per capita index (1950 = 100)
# --------------------------------------------------

axes[1, 0].plot(
    years,
    cambodia["gdp_index"],
    linewidth=2
)

axes[1, 0].axhline(
    y=100,
    linestyle="--",
    linewidth=1.5,
    color="grey",
    label="1950 = 100"
)

axes[1, 0].set_title(
    "Panel C: GDP per Capita Index (1950 = 100)"
)

axes[1, 0].set_xlabel("Year")
axes[1, 0].set_ylabel("GDP Index")
axes[1, 0].legend()
axes[1, 0].grid(alpha=0.3)

# --------------------------------------------------
# Panel D: Log GDP, Moving Average and HP Trend
# --------------------------------------------------

axes[1, 1].plot(
    years,
    cambodia["log_gdp"],
    color="steelblue",
    alpha=0.6,
    linewidth=1.5,
    label="Log GDP per Capita"
)

axes[1, 1].plot(
    years,
    cambodia["moving_average"],
    color="orange",
    linewidth=2,
    label="5-Year Moving Average"
)

axes[1, 1].plot(
    years,
    cambodia["hp_trend"],
    color="green",
    linewidth=2,
    label="HP Trend (lambda=100)"
)

axes[1, 1].set_title(
    "Panel D: Moving Average vs HP Trend"
)

axes[1, 1].set_xlabel("Year")
axes[1, 1].set_ylabel("Log GDP per Capita")
axes[1, 1].legend()
axes[1, 1].grid(alpha=0.3)

# --------------------------------------------------
# 5. Overall figure title and layout
# --------------------------------------------------

fig.suptitle(
    "Cambodia: GDP per Capita, 1950-2022",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

# --------------------------------------------------
# 6. Save SVG in the project's figures folder
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent.parent

figures_folder = project_folder / "figures"
figures_folder.mkdir(exist_ok=True)

output_path = figures_folder / "Figure3_Cambodia_GDP.svg"

plt.savefig(
    output_path,
    format="svg",
    bbox_inches="tight"
)

print("\nFigure 3 created successfully!")
print("Saved at:", output_path)

plt.show()

