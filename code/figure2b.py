# Question 2b: Country Profiles (Small Multiples)

import matplotlib.pyplot as plt

assigned_countries = ['CAN', 'TUR', 'VNM', 'KHM', 'EGY', 'PAK']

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

profile_data = q1_data[
    q1_data['iso3'].isin(assigned_countries)
].copy()

fig, axes = plt.subplots(2, 3, figsize=(15, 9))

for ax, country_code in zip(axes.flatten(), assigned_countries):
    row = profile_data[
        profile_data['iso3'] == country_code
    ].iloc[0]

    values = row[score_columns].values
    color = 'red' if country_code == 'KHM' else 'grey'

    ax.barh(score_labels, values, color=color)
    ax.set_xlim(0, 1)
    ax.set_title(country_code)
    ax.set_xlabel('Goalpost Score (0–1)')
    ax.grid(axis='x', alpha=0.3)

plt.suptitle(
    'Figure 2b: Profiles of Six Countries on Six Indicators',
    fontsize=15
)

plt.tight_layout()
plt.savefig('Figure2b_Profiles.svg', format='svg')
plt.show()
