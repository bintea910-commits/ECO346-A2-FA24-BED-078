
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------
# 1. Read MPD data directly from GitHub
# ---------------------------------

url = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/mpd2023.csv"

mpd = pd.read_csv(url)

# ---------------------------------
# 2. Prepare panel: 141 countries
# ---------------------------------

panel = mpd[
    (mpd['year'] >= 1950) &
    (mpd['year'] <= 2022)
].copy()

exclude = ['RUS', 'SUN', 'CSK', 'YUG']
panel = panel[~panel['countrycode'].isin(exclude)].copy()

complete_countries = (
    panel.groupby('countrycode')
    .filter(
        lambda x: x['year'].nunique() == 73
        and x['gdppc'].notna().all()
    )['countrycode'].unique()
)

panel = panel[
    panel['countrycode'].isin(complete_countries)
].copy()

panel = panel.sort_values(
    ['countrycode', 'year']
).reset_index(drop=True)

assigned_countries = ['KHM', 'TUR', 'CAN', 'EGY', 'VNM', 'PAK']

colors = {
    'KHM': 'red',
    'TUR': 'blue',
    'CAN': 'green',
    'EGY': 'orange',
    'VNM': 'purple',
    'PAK': 'brown'
}

# ---------------------------------
# 3. Figure 4a: GDP comparison
# ---------------------------------

fig, ax = plt.subplots(figsize=(15, 9))

for code, group in panel.groupby('countrycode'):
    ax.plot(
        group['year'],
        group['gdppc'],
        color='grey',
        alpha=0.22,
        linewidth=0.8
    )

for code in assigned_countries:
    group = panel[panel['countrycode'] == code]

    ax.plot(
        group['year'],
        group['gdppc'],
        color=colors[code],
        linewidth=2.2,
        label=code
    )

    last_row = group.iloc[-1]

    ax.text(
        last_row['year'] + 0.5,
        last_row['gdppc'],
        code,
        color=colors[code],
        fontsize=9
    )

ax.set_yscale('log')
ax.set_title('GDP per Capita Across 141 Countries (1950–2022)')
ax.set_xlabel('Year')
ax.set_ylabel('GDP per Capita (Log Scale)')
ax.legend(title='Assigned Countries')
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig('Figure4a_GDP_Comparison.svg', format='svg')
plt.show()
plt.close()

# ---------------------------------
# 4. Calculate doubling years
# ---------------------------------

doubling_years = {}

for code, group in panel.groupby('countrycode'):
    group = group.sort_values('year')

    base_gdp = group.loc[
        group['year'] == 1950, 'gdppc'
    ].iloc[0]

    double_gdp = 2 * base_gdp

    crossed = group[group['gdppc'] >= double_gdp]

    if len(crossed) > 0:
        doubling_years[code] = crossed['year'].iloc[0]

print("Doubling years of assigned countries:")

for code in assigned_countries:
    print(code, doubling_years.get(code, "Not reached"))


# ---------------------------------
# 5. Figure 4b: Doubling event-time
# ---------------------------------

fig, ax = plt.subplots(figsize=(13, 8))

for code in assigned_countries:

    group = panel[
        panel['countrycode'] == code
    ].copy()

    doubling_year = doubling_years[code]

    group['event_time'] = (
        group['year'] - doubling_year
    )

    doubling_gdp = group.loc[
        group['year'] == doubling_year, 'gdppc'
    ].iloc[0]

    group['gdp_index'] = (
        group['gdppc'] / doubling_gdp
    ) * 100

    group = group[
        (group['event_time'] >= -10) &
        (group['event_time'] <= 25)
    ]

    ax.plot(
        group['event_time'],
        group['gdp_index'],
        color=colors[code],
        linewidth=2.2,
        label=code
    )

ax.axvline(0, color='black', linestyle='--', alpha=0.6)
ax.axhline(100, color='black', linestyle=':', alpha=0.6)

ax.set_title('GDP per Capita Around the Doubling Year')
ax.set_xlabel('Years Before / After Doubling (t = 0)')
ax.set_ylabel('GDP per Capita Index (Doubling Year = 100)')

ax.legend(title='Six Assigned Countries')
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig('Figure4b_Doubling_Event_Time.svg', format='svg')
plt.show()
plt.close()

