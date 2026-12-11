
# ECO346 Assignment 2 - Question 3
# Cambodia GDP per Capita Analysis (1950-2022)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.filters.hp_filter import hpfilter

# Read MPD data directly from GitHub
mpd_url = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/mpd2023.csv"
mpd = pd.read_csv(mpd_url)

# Select Cambodia, 1950-2022
khm = mpd[
    (mpd['countrycode'] == 'KHM') &
    (mpd['year'] >= 1950) &
    (mpd['year'] <= 2022)
].copy()

khm = khm.sort_values('year').reset_index(drop=True)

# Check complete observations
assert len(khm) == 73
assert khm['gdppc'].notna().all()

years = khm['year']
gdp = khm['gdppc']

# Log GDP per capita
log_gdp = np.log(gdp)

# GDP per capita index (1950 = 100)
base_year_gdp = khm.loc[khm['year'] == 1950, 'gdppc'].iloc[0]
gdp_index = (gdp / base_year_gdp) * 100

# Centered 5-year moving average
moving_average = log_gdp.rolling(
    window=5, center=True
).mean()

# HP trend, annual data lambda = 100
cycle, hp_trend = hpfilter(log_gdp, lamb=100)

# Four-panel figure
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Panel A: Linear scale
axes[0, 0].plot(years, gdp)
axes[0, 0].set_title('A. GDP per Capita (Linear Scale)')
axes[0, 0].set_xlabel('Year')
axes[0, 0].set_ylabel('GDP per capita')

# Panel B: Log scale
axes[0, 1].plot(years, gdp)
axes[0, 1].set_yscale('log')
axes[0, 1].set_title('B. GDP per Capita (Log Scale)')
axes[0, 1].set_xlabel('Year')
axes[0, 1].set_ylabel('GDP per capita')

# Panel C: Index, 1950 = 100
axes[1, 0].plot(years, gdp_index)
axes[1, 0].axhline(100, linestyle='--', alpha=0.6)
axes[1, 0].set_title('C. GDP per Capita Index (1950 = 100)')
axes[1, 0].set_xlabel('Year')
axes[1, 0].set_ylabel('Index')

# Panel D: Log GDP, moving average and HP trend
axes[1, 1].plot(
    years, log_gdp,
    label='Log GDP per capita',
    alpha=0.4
)
axes[1, 1].plot(
    years, moving_average,
    label='Centered 5-year moving average'
)
axes[1, 1].plot(
    years, hp_trend,
    label='HP trend (lambda = 100)'
)
axes[1, 1].set_title('D. Log GDP and Trend')
axes[1, 1].set_xlabel('Year')
axes[1, 1].set_ylabel('Log GDP per capita')
axes[1, 1].legend(fontsize=8)

fig.suptitle(
    'Cambodia: GDP per Capita, 1950-2022',
    fontsize=16
)

plt.tight_layout()
plt.savefig('Figure3_Cambodia_GDP.svg', format='svg')
plt.show()

print("Figure 3 successfully created.")
