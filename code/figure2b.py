
# -----------------------------------------
# Question 2b: Country Profiles
# Small Multiples using Fixed Goalposts
# -----------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------
# 1. Load WDI data directly from GitHub
# -----------------------------------------

wdi_url = (
    "https://raw.githubusercontent.com/"
    "rafi-amiruddin/DVTE/main/data/wdi_multi.csv"
)

wdi = pd.read_csv(wdi_url)

wdi['year'] = pd.to_numeric(
    wdi['year'], errors='coerce'
)

print("WDI data loaded successfully!")

# -----------------------------------------
# 2. Select eight Q1 indicators
# -----------------------------------------

indicators = [
    'gdppc_ppp',
    'life_exp',
    'u5mr',
    'ter_gross',
    'internet',
    'lfp_female',
    'fertility',
    'urban'
]

# -----------------------------------------
# 3. Build latest_data
# Latest available values from 2019-2024
# -----------------------------------------

latest_data = (
    wdi[['iso3']]
    .drop_duplicates()
    .copy()
)

for indicator in indicators:

    temp = wdi[
        wdi['year'].between(2019, 2024)
    ][['iso3', 'year', indicator]].copy()

    temp = temp.dropna(subset=[indicator])

    temp = temp.sort_values(
        'year',
        ascending=False
    )

    temp = temp.drop_duplicates('iso3')

    latest_data = latest_data.merge(
        temp[['iso3', indicator]],
        on='iso3',
        how='left'
    )

# Keep countries with all eight indicators
q1_data = latest_data.dropna(
    subset=indicators
).copy()

print(
    "Countries before removing missing values:",
    len(latest_data)
)

print(
    "Countries after removing missing values:",
    len(q1_data)
)

if len(q1_data) != 137:
    raise ValueError(
        "Expected 137 complete countries. "
        "Check the Q1 data-selection method."
    )

# -----------------------------------------
# 4. Check valid values
# -----------------------------------------

if (q1_data['gdppc_ppp'] <= 0).any():
    raise ValueError("GDP per capita must be positive.")

if (q1_data['u5mr'] < 0).any():
    raise ValueError("Under-5 mortality cannot be negative.")

# -----------------------------------------
# 5. Calculate scores using fixed goalposts
# All scores are clipped to 0-1
# -----------------------------------------

# GDP per capita: logarithmic goalposts
score_gdp = (
    (np.log(q1_data['gdppc_ppp']) - np.log(100))
    / (np.log(75000) - np.log(100))
).clip(0, 1)

# Life expectancy: 20 to 85 years
score_life = (
    (q1_data['life_exp'] - 20) / (85 - 20)
).clip(0, 1)

# Under-5 mortality: reversed goalposts, 200 to 0
score_u5mr = (
    (200 - q1_data['u5mr']) / 200
).clip(0, 1)

# Tertiary enrollment: 0 to 100
score_ter = (
    q1_data['ter_gross'] / 100
).clip(0, 1)

# Internet use: 0 to 100
score_internet = (
    q1_data['internet'] / 100
).clip(0, 1)

# Female labour force participation: 0 to 100
score_female = (
    q1_data['lfp_female'] / 100
).clip(0, 1)

# Add scores to q1_data
q1_data['score_gdp'] = score_gdp
q1_data['score_life'] = score_life
q1_data['score_u5mr'] = score_u5mr
q1_data['score_ter'] = score_ter
q1_data['score_internet'] = score_internet
q1_data['score_female'] = score_female

print("\nSix fixed-goalpost scores calculated!")
print("All scores are between 0 and 1.")

# -----------------------------------------
# 6. Define assigned countries
# -----------------------------------------

assigned_countries = [
    'CAN', 'TUR', 'VNM', 'KHM', 'EGY', 'PAK'
]

score_columns = [
    'score_gdp',
    'score_life',
    'score_u5mr',
    'score_ter',
    'score_internet',
    'score_female'
]

score_labels = [
    'GDP per capita',
    'Life expectancy',
    'Under-5 mortality',
    'Tertiary enrollment',
    'Internet use',
    'Female labour force'
]

# -----------------------------------------
# 7. Create profile_data
# -----------------------------------------

profile_data = q1_data[
    q1_data['iso3'].isin(assigned_countries)
].copy()

found_countries = set(profile_data['iso3'])

missing_countries = (
    set(assigned_countries) - found_countries
)

if missing_countries:
    raise ValueError(
        f"Missing assigned countries: {missing_countries}"
    )

profile_data = (
    profile_data
    .set_index('iso3')
    .loc[assigned_countries]
)

print("\nSix assigned countries' scores:")
print(profile_data[score_columns].round(3))

# -----------------------------------------
# 8. Draw six country profiles
# -----------------------------------------

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9)
)

for ax, country_code in zip(
    axes.flatten(),
    assigned_countries
):

    values = profile_data.loc[
        country_code, score_columns
    ].values

    color = (
        'red' if country_code == 'KHM'
        else 'grey'
    )

    ax.barh(
        score_labels,
        values,
        color=color
    )

    ax.set_xlim(0, 1)
    ax.set_title(country_code)
    ax.set_xlabel('Goalpost Score (0–1)')
    ax.grid(axis='x', alpha=0.3)

plt.suptitle(
    'Figure 2b: Profiles of Six Countries on Six Indicators',
    fontsize=15
)

plt.tight_layout()

# -----------------------------------------
# 9. Save SVG in figures folder
# -----------------------------------------

base_dir = Path(__file__).resolve().parent.parent

figures_dir = base_dir / 'figures'
figures_dir.mkdir(exist_ok=True)

output_file = figures_dir / 'Figure2b_Profiles.svg'

plt.savefig(
    output_file,
    format='svg',
    bbox_inches='tight'
)

plt.show()
plt.close()

print("\nFigure 2b created successfully!")
print("Saved at:", output_file)
