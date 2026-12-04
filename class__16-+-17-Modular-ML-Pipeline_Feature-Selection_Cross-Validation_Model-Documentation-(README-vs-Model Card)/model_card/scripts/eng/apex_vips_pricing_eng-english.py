import matplotlib.pyplot as plt
import numpy as np

# Global Dark Mode Configuration (#0D1117 - GitHub Dark)
plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(9.5, 6), facecolor='#0D1117')
ax.set_facecolor('#0D1117')

plans = [
    'Bronze Plan (Monthly)',
    'Silver Plan (Quarterly)',
    'Gold Plan (Lifetime)',
    'Trophy Plan (Premium)',
    'Trophy + Order Bump (+$10)'
]
prices = [19.90, 24.90, 29.90, 49.90, 59.90]
colors = ['#8B0000', '#A81C1C', '#C63838', '#E45454', '#FF7B7B']

bars = ax.barh(plans, prices, color=colors, height=0.55, edgecolor='#FF7B7B', linewidth=0.8)

for bar in bars:
    w = bar.get_width()
    ax.text(w + 1.2, bar.get_y() + bar.get_height()/2, f'R$ {w:.2f}',
            va='center', ha='left', color='#FFFFFF', fontweight='bold', fontsize=10)

ax.set_xlabel('Nominal Package Value (BRL R$)', fontsize=11, fontweight='bold', color='#8B949E')
ax.set_title('Price Anchoring & Order Bump Financial Model (Apex VIPs Telegram Bot)', fontsize=13, fontweight='bold', color='#FF7B7B', pad=20, loc='left')
ax.set_xlim(0, 70)
ax.xaxis.grid(True, linestyle='--', alpha=0.2, color='#8B949E')

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_color('#30363D')
ax.spines['bottom'].set_color('#30363D')

ax.text(0, -0.14, 'Source: Telegram Bot Financial Engineering Analysis (Study 18 - R$ 72,481.00)', 
        transform=ax.transAxes, fontsize=8, fontstyle='italic', color='#8B949E')

plt.tight_layout()
plt.savefig('/workspace/scratch/apex_vips_pricing_eng-english.png', dpi=200, bbox_inches='tight', facecolor='#0D1117')
plt.close()
print('English chart generated successfully!')
