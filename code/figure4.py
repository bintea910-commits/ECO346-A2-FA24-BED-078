
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Read Maddison Project Database directly
# --------------------------------------------------

url = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/mpd2023.csv"

mpd = pd.read_csv(url)

mpd["year"] = pd.to_numeric(mpd["year"], errors="coerce")

# --------------------------------------------------
# 2. Prepare panel: 1950-2022
# --------------------------------------------------

panel = mpd[
    (mpd["year"] >= 1950) &
    (mpd["year"] <= 2022)
].copy()

# Exclude historical country aggregates
exclude = ["RUS", "SUN", "CSK", "YUG"]

panel = panel[
    ~panel["countrycode"].isin(exclude)
].copy()

# Keep countries with complete annual observations
complete_countries = (
    panel.groupby("countrycode")
    .filter(
        lambda x:
        x["year"].nunique() == 73
        and x["gdppc"].notna().all()
    )["countrycode"]
    .unique()
)

panel = panel[
    panel["countrycode"].isin(complete_countries)
].copy()

panel = panel.sort_values(
    ["countrycode", "year"]
).reset_index(drop=True)

print("Complete countries:", panel["countrycode"].nunique())

# Assigned countries
assigned_countries = [
    "KHM", "TUR", "CAN", "EGY", "VNM", "PAK"
]

# Country colours
colors = {
    "KHM": "red",
    "TUR": "blue",
    "CAN": "green",
    "EGY": "orange",
    "VNM": "purple",
    "PAK": "brown"
}

# Check assigned countries
available = panel["countrycode"].unique()

for code in assigned_countries:
    if code not in available:
        raise ValueError(f"{code} is missing from the dataset.")

# --------------------------------------------------
# 3. Prepare output folder
# --------------------------------------------------

project_folder = Path(__file__).resolve().parent.parent

figures_folder = project_folder / "figures"
figures_folder.mkdir(exist_ok=True)

# --------------------------------------------------
# 4. Figure 4a: GDP comparison
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(15, 9))

# All 141 countries in grey
for code, group in panel.groupby("countrycode"):

    ax.plot(
        group["year"],
        group["gdppc"],
        color="grey",
        alpha=0.22,
        linewidth=0.8
    )

# Highlight six assigned countries
for code in assigned_countries:

    group = panel[
        panel["countrycode"] == code
    ]

    ax.plot(
        group["year"],
        group["gdppc"],
        color=colors[code],
        linewidth=2.2,
        label=code
    )

    last_row = group.iloc[-1]

    ax.text(
        last_row["year"] + 0.5,
        last_row["gdppc"],
        code,
        color=colors[code],
        fontsize=9
    )

ax.set_yscale("log")

ax.set_title(
    "GDP per Capita Across 141 Countries (1950-2022)"
)

ax.set_xlabel("Year")
ax.set_ylabel("GDP per Capita (Log Scale)")

ax.legend(title="Assigned Countries")
ax.grid(alpha=0.2)

plt.tight_layout()

output_4a = figures_folder / "Figure4a_GDP_Comparison.svg"

plt.savefig(
    output_4a,
    format="svg",
    bbox_inches="tight"
)

print("\nFigure 4a created successfully!")
print("Saved at:", output_4a)

plt.show()
plt.close()

# --------------------------------------------------
# 5. Calculate doubling years
# --------------------------------------------------

doubling_years = {}

for code, group in panel.groupby("countrycode"):

    group = group.sort_values("year")

    base_row = group[
        group["year"] == 1950
    ]

    if base_row.empty:
        continue

    base_gdp = base_row["gdppc"].iloc[0]

    double_gdp = 2 * base_gdp

    crossed = group[
        group["gdppc"] >= double_gdp
    ]

    if not crossed.empty:

        doubling_years[code] = int(
            crossed["year"].iloc[0]
        )

print("\nDoubling years of assigned countries:")

for code in assigned_countries:

    year = doubling_years.get(code, "Not reached")

    print(code, year)

# Check that all assigned countries reached doubling
for code in assigned_countries:

    if code not in doubling_years:
        raise ValueError(
            f"Doubling year not found for {code}."
        )

# --------------------------------------------------
# 6. Figure 4b: Doubling event-time graph
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(13, 8))

for code in assigned_countries:

    group = panel[
        panel["countrycode"] == code
    ].copy()

    doubling_year = doubling_years[code]

    # Event time: zero is the doubling year
    group["event_time"] = (
        group["year"] - doubling_year
    )

    doubling_gdp = group.loc[
        group["year"] == doubling_year,
        "gdppc"
    ].iloc[0]

    # GDP index: 100 in the doubling year
    group["gdp_index"] = (
        group["gdppc"] / doubling_gdp
    ) * 100

    # Keep 10 years before and 25 years after doubling
    group = group[
        (group["event_time"] >= -10) &
        (group["event_time"] <= 25)
    ]

    ax.plot(
        group["event_time"],
        group["gdp_index"],
        color=colors[code],
        linewidth=2.2,
        label=code
    )

ax.axvline(
    0,
    color="black",
    linestyle="--",
    alpha=0.6
)

ax.axhline(
    100,
    color="black",
    linestyle=":",
    alpha=0.6
)

ax.set_title(
    "GDP per Capita Around the Doubling Year"
)

ax.set_xlabel(
    "Years Before / After Doubling (t = 0)"
)

ax.set_ylabel(
    "GDP per Capita Index (Doubling Year = 100)"
)

ax.legend(title="Six Assigned Countries")
ax.grid(alpha=0.2)

plt.tight_layout()

output_4b = figures_folder / "Figure4b_Doubling_Event_Time.svg"

plt.savefig(
    output_4b,
    format="svg",
    bbox_inches="tight"
)

print("\nFigure 4b created successfully!")
print("Saved at:", output_4b)

plt.show()
plt.close()

# --------------------------------------------------
# 7. Figure 4c: Sigma convergence
# --------------------------------------------------

# Natural log of GDP per capita
panel["log_gdppc"] = np.log(panel["gdppc"])

# Standard deviation across all countries for each year
all_countries_sd = (
    panel.groupby("year")["log_gdppc"]
    .std()
)

# Select only six assigned countries
six_country_panel = panel[
    panel["countrycode"].isin(assigned_countries)
].copy()

# Standard deviation across six assigned countries for each year
six_countries_sd = (
    six_country_panel.groupby("year")["log_gdppc"]
    .std()
)

# Create Figure 4c
fig, ax = plt.subplots(figsize=(12, 7))

ax.plot(
    six_countries_sd.index,
    six_countries_sd.values,
    linewidth=2.5,
    label="Six Assigned Countries"
)

ax.plot(
    all_countries_sd.index,
    all_countries_sd.values,
    linewidth=2.5,
    label="All 141 Countries"
)

ax.set_title(
    "Sigma Convergence: Dispersion of Log GDP per Capita"
)

ax.set_xlabel("Year")
ax.set_ylabel("Standard Deviation of Log GDP per Capita")

ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

output_4c = figures_folder / "Figure4c_Sigma_Convergence.svg"

plt.savefig(
    output_4c,
    format="svg",
    bbox_inches="tight"
)

print("\nFigure 4c created successfully!")
print("Saved at:", output_4c)

# Print beginning and ending dispersion values
print("\nSigma convergence values:")

print(
    "Six Assigned Countries:",
    round(six_countries_sd.loc[1950], 6),
    "->",
    round(six_countries_sd.loc[2022], 6)
)

print(
    "All 141 Countries:",
    round(all_countries_sd.loc[1950], 6),
    "->",
    round(all_countries_sd.loc[2022], 6)
)

plt.show()
plt.close()

# --------------------------------------------------
# 8. Final confirmation
# --------------------------------------------------

print("\nAll Figure 4 panels created successfully!")

print("Figure 4a:", output_4a)
print("Figure 4b:", output_4b)
print("Figure 4c:", output_4c)
