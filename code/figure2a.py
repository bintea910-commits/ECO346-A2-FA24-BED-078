# Question 2a: Spearman Correlation Heatmap

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

# Use the 137 complete countries from Q1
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

heatmap_data = q1_data[indicators].copy()

# Log-transform GDP per capita
heatmap_data['gdppc_ppp'] = np.log(heatmap_data['gdppc_ppp'])

# Spearman correlation
corr = heatmap_data.corr(method='spearman')

# Reorder indicators so related indicators appear close together
distance = 1 - corr
np.fill_diagonal(distance.values, 0)
linkage_matrix = linkage(
    squareform(distance.values, checks=False),
    method='average'
)
order = leaves_list(linkage_matrix)

corr = corr.iloc[order, order]
ordered_labels = [labels[i] for i in order]

# Draw heatmap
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

plt.title('Figure 2a: Spearman Correlations Among Eight Indicators')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig('Figure2a_Correlation_Heatmap.svg', format='svg')
plt.show()
