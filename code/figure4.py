
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. LOAD DATA DIRECTLY FROM SOURCE
# --------------------------------------------------

DATA_URL = (
    "https://raw.githubusercontent.com/rafi-amiruddin/"
    "DVTE/main/data/mpd2023.csv"
)

df = pd.read_csv(DATA_URL)

# Check required columns
required_columns = ["countrycode", "year", "gdppc"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["gdppc"] = pd.to_numeric(df["gdppc"], errors="coerce")

# Keep period 1950–2022 and positive GDP values
df = df[
    (df["year"] >= 1950) &
    (df["year"] <= 2022) &
    (df["gdppc"] > 0)
].copy()

df["year"] = df["year"].astype(int)

# --------------------------------------------------
# 2. SELECT COMPLETE-CASE COUNTRY SAMPLE
# --------------------------------------------------

# Exclude historical country entities
excluded_codes = ["RUS", "SUN", "CSK", "YUG"]

df = df[
    ~df["countrycode"].isin(excluded_codes)
].copy()

# Wide-format country-year GDP data
gdp_wide = df.pivot_table(
    index="year",
    columns="countrycode",
    values="gdppc",
    aggfunc="mean"
)

# Keep countries with observations in every year 1950–2022
required_years = list(range(1950, 2023))

gdp_wide = gdp_wide.reindex(required_years)

gdp_wide = gdp_wide.dropna(axis=1, how="any")

print("Complete countries:", len(gdp_wide.columns))
print("Years:", gdp_wide.index.min(), "-", gdp_wide.index.max())

if len(gdp_wide.columns) != 141:
    print(
        "WARNING: Expected 141 complete countries. "
        "Check the sample selection against the assignment."
    )

# --------------------------------------------------
# 3. SIX ASSIGNED COUNTRIES
# --------------------------------------------------

assigned_countries = {
    "KHM": "Cambodia",
    "TUR": "Türkiye",
    "CAN": "Canada",
    "EGY": "Egypt",
    "VNM": "Viet Nam",
    "PAK": "Pakistan"
}

missing_countries = (
    set(assigned_countries.keys()) -
    set(gdp_wide.columns)
)

if missing_countries:
    raise ValueError(
        f"Assigned countries missing from sample: {missing_countries}"
    )

focus_colors = {
    "KHM": "red",
    "TUR": "blue",
    "CAN": "green",
    "EGY": "orange",
    "VNM": "purple",
    "PAK": "brown"
}

# --------------------------------------------------
# 4. FIGURE 4a: GDP PER CAPITA ACROSS COUNTRIES
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 7))

# Background lines for all countries
for country in gdp_wide.columns:

    if country in assigned_countries:
        continue

    ax.plot(
        gdp_wide.index,
        gdp_wide[country],
        color="grey",
        alpha=0.22,
        linewidth=0.8
    )

# Highlight the six assigned countries
for code, name in assigned_countries.items():

    ax.plot(
        gdp_wide.index,
        gdp_wide[code],
        color=focus_colors[code],
        linewidth=2.2,
        label=name
    )

ax.set_yscale("log")

ax.set_title(
    "GDP per Capita Across 141 Countries (1950–2022)",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Year", fontsize=12)
ax.set_ylabel("GDP per Capita (Log Scale)", fontsize=12)

ax.grid(
    linestyle="--",
    alpha=0.25
)

ax.legend(
    title="Assigned Countries",
    fontsize=9,
    frameon=False
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

# --------------------------------------------------
# 5. FIGURE 4b: EVENT-TIME GDP DOUBLING
# --------------------------------------------------

event_rows = []

for code, name in assigned_countries.items():

    series = gdp_wide[code].dropna()

    # Baseline GDP per capita in 1950
    baseline = series.loc[1950]

    # First year GDP reaches at least twice the 1950 level
    doubling_candidates = series[
        series >= 2 * baseline
    ]

    if doubling_candidates.empty:
        print(f"WARNING: No doubling year found for {name}")
        continue

    doubling_year = int(doubling_candidates.index[0])

    # Event-time index: 100 in doubling year
    event_start = doubling_year - 20
    event_end = doubling_year + 20

    event_series = series.loc[
        (series.index >= event_start) &
        (series.index <= event_end)
    ]

    for year, value in event_series.items():

        event_time = int(year - doubling_year)

        index_value = (
            value / series.loc[doubling_year]
        ) * 100

        event_rows.append({
            "country": name,
            "iso3": code,
            "event_time": event_time,
            "index": index_value,
            "doubling_year": doubling_year
        })

    print(
        f"{name}: GDP doubling year = {doubling_year}"
    )

event_data = pd.DataFrame(event_rows)

if event_data.empty:
    raise ValueError("No event-time observations were created.")

fig, ax = plt.subplots(figsize=(12, 7))

for code, name in assigned_countries.items():

    country_data = event_data[
        event_data["iso3"] == code
    ].sort_values("event_time")

    if country_data.empty:
        continue

    ax.plot(
        country_data["event_time"],
        country_data["index"],
        linewidth=2.2,
        color=focus_colors[code],
        label=name
    )

ax.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1.3,
    label="Doubling year"
)

ax.axhline(
    100,
    color="grey",
    linestyle=":",
    linewidth=1
)

ax.set_title(
    "GDP per Capita Around the Doubling Year",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel(
    "Years Relative to GDP Doubling Year",
    fontsize=12
)

ax.set_ylabel(
    "GDP per Capita Index (Doubling Year = 100)",
    fontsize=12
)

ax.grid(
    linestyle="--",
    alpha=0.25
)

ax.legend(
    frameon=False,
    fontsize=9
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

# --------------------------------------------------
# 6. FIGURE 4c: SIGMA CONVERGENCE
# --------------------------------------------------

# Natural log of GDP per capita
log_gdp = np.log(gdp_wide)

# Standard deviation across all 141 countries
sigma_all = log_gdp.std(axis=1)

# Standard deviation across six assigned countries
six_codes = list(assigned_countries.keys())

sigma_six = log_gdp[six_codes].std(axis=1)

sigma_data = pd.DataFrame({
    "year": gdp_wide.index,
    "Six Assigned Countries": sigma_six.values,
    "All Countries": sigma_all.values
})

fig, ax = plt.subplots(figsize=(12, 7))

ax.plot(
    sigma_data["year"],
    sigma_data["Six Assigned Countries"],
    color="red",
    linewidth=2.3,
    label="Six Assigned Countries"
)

ax.plot(
    sigma_data["year"],
    sigma_data["All Countries"],
    color="steelblue",
    linewidth=2.3,
    label="All 141 Countries"
)

ax.set_title(
    "Sigma Convergence: Dispersion of Log GDP per Capita",
    fontsize=15,
    fontweight="bold"
)

ax.set_xlabel("Year", fontsize=12)

ax.set_ylabel(
    "Standard Deviation of Log GDP per Capita",
    fontsize=12
)

ax.grid(
    linestyle="--",
    alpha=0.25
)

ax.legend(
    frameon=False,
    fontsize=10
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

# --------------------------------------------------
# 7. SAVE ALL THREE FIGURES
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FIGURES_DIR = BASE_DIR / "figures"

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Figure 4a
file_4a = FIGURES_DIR / "Figure4a_GDP_Comparison.svg"

figures = plt.get_fignums()

# Save current Figure 4c first
fig_4c = plt.gcf()

# Retrieve figures in creation order
all_figures = [
    plt.figure(number)
    for number in figures
]

fig_4a = all_figures[0]
fig_4b = all_figures[1]
fig_4c = all_figures[2]

fig_4a.savefig(
    file_4a,
    format="svg",
    bbox_inches="tight"
)

file_4b = FIGURES_DIR / "Figure4b_Doubling_Event_Time.svg"

fig_4b.savefig(
    file_4b,
    format="svg",
    bbox_inches="tight"
)

file_4c = FIGURES_DIR / "Figure4c_Sigma_Convergence.svg"

fig_4c.savefig(
    file_4c,
    format="svg",
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 8. FINAL OUTPUT
# --------------------------------------------------

print("\nAll Figure 4 panels created successfully!")

print("Figure 4a:", file_4a)
print("Figure 4b:", file_4b)
print("Figure 4c:", file_4c)

print("\nSigma convergence values:")

print(
    sigma_data[
        sigma_data["year"].isin([1950, 2022])
    ].round(4).to_string(index=False)
)
