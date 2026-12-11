
# -----------------------------------------
# Figure 2a: Spearman Correlation Heatmap
# -----------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from pathlib import Path

# -----------------------------------------
# 1. Load original WDI data directly
# -----------------------------------------

wdi_url = (
    "https://raw.githubusercontent.com/"
    "rafi-amiruddin/DVTE/main/data/wdi_multi.csv"
)

wdi = pd.read_csv(wdi_url)

# Convert year to numeric
wdi['year'] = pd.to_numeric(wdi['year'], errors='coerce')

print("WDI data loaded successfully!")
print("Original observations:", len(wdi))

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

# Check required columns
required_columns = ['iso3', 'year'] + indicators

missing_columns = [
    col for col in required_columns
    if col not in wdi.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in WDI data: {missing_columns}"
    )

# -----------------------------------------
# 3. Select latest available values
#    between 2019 and 2024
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

print("\nCountries before removing missing values:",
      len(latest_data))

print("Countries after removing missing values:",
      len(q1_data))

print("\nQ1 data preview:")
print(q1_data.head(10))

if len(q1_data) != 137:
    print(
        "\nWARNING: Expected 137 complete countries. "
        "Please compare this result with your Q1 notebook."
    )

# -----------------------------------------
# 4. Prepare heatmap data
# -----------------------------------------

heatmap_data = q1_data[indicators].copy()

# Log-transform GDP per capita
heatmap_data['gdppc_ppp'] = np.log(
    heatmap_data['gdppc_ppp']
)

# Spearman correlation
corr = heatmap_data.corr(
    method='spearman'
)

# -----------------------------------------
# 5. Reorder indicators using clustering
# -----------------------------------------


distance = 1 - corr

# Create a writable NumPy array
distance_values = distance.to_numpy(copy=True)

# Set diagonal values to zero
np.fill_diagonal(distance_values, 0)

linkage_matrix = linkage(
    squareform(distance_values, checks=False),
    method='average'
)

order = leaves_list(linkage_matrix)

corr = corr.iloc[order, order]

labels = [
    'GDP per capita (log)',
    'Life expectancy',
    'Under-5 mortality',
    'Tertiary enrollment',
    'Internet use',
    'Female labour force',
    'Fertility',
    'Urban population'
]

ordered_labels = [
    labels[i] for i in order
]

# -----------------------------------------
# 6. Draw heatmap
# -----------------------------------------

plt.figure(figsize=(10, 8))

sns.heatmap(
    corr,
    annot=True,
    fmt='.2f',
    cmap='RdBu_r',
    center=0,
    vmin=-1,
    vmax=1,
    xticklabels=ordered_labels,
    yticklabels=ordered_labels
)

plt.title(
    'Figure 2a: Spearman Correlations Among Eight Indicators'
)

plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)

plt.tight_layout()

# -----------------------------------------
# 7. Save SVG in figures folder
# -----------------------------------------

base_dir = Path(__file__).resolve().parent.parent
figures_dir = base_dir / 'figures'

figures_dir.mkdir(exist_ok=True)

output_file = (
    figures_dir / 'Figure2a_Correlation_Heatmap.svg'
)

plt.savefig(
    output_file,
    format='svg',
    bbox_inches='tight'
)

plt.show()
plt.close()

print("\nFigure 2a created successfully!")
print("Saved at:", output_file)
