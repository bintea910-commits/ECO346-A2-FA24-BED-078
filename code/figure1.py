import matplotlib.pyplot as plt

indices = ['I1', 'I2', 'I3']

data = {
    'CAN': [21, 21, 17],
    'TUR': [22, 22, 35],
    'VNM': [86, 82, 69],
    'KHM': [106, 106, 92],
    'EGY': [92, 85, 94],
    'PAK': [115, 111, 117],
}

plt.figure(figsize=(10, 6))

for country, values in data.items():
    if country == 'KHM':
        plt.plot(indices, values, marker='o', markersize=8,
                 linewidth=3.0, label=country, color='red', zorder=5)
    else:
        plt.plot(indices, values, marker='o', markersize=6,
                 linewidth=1.5, label=country, color='grey', alpha=0.7)

plt.ylim(135, 15)
plt.yticks([20, 40, 60, 80, 100, 120])
plt.ylabel('World Rank (1 = Highest)', fontsize=12)
plt.title('Figure 1: Rankings of Six Countries Across Three Indices', fontsize=13, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title='Country', loc='upper left', bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig('../figures/Figure1_Slopegraph.svg', format='svg')
plt.show()