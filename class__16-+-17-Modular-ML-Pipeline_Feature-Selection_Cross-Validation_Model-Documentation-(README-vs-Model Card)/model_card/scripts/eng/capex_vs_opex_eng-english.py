import matplotlib.pyplot as plt
import numpy as np

plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(9, 5.5), facecolor='#0D1117')
ax.set_facecolor('#0D1117')

categories = ['Initial Capital (CapEx)', 'Maintenance / Refills', 'Ban Risk (Loss)']
physical = [35000, 2500, 15000]
cloud = [0, 800, 500]

x = np.arange(len(categories))
width = 0.35

rects1 = ax.bar(x - width/2, physical, width, label='Physical Hardware (30-50 Devices)', color='#8B0000', edgecolor='#FF4D4D')
rects2 = ax.bar(x + width/2, cloud, width, label='Cloud Phones (DuoPlus/PhoneGrid)', color='#FF7B7B', edgecolor='#FFFFFF')

ax.set_ylabel('Estimated Cost (BRL R$)', fontsize=11, fontweight='bold', color='#8B949E')
ax.set_title('Financial Comparison: Physical Hardware vs. Cloud Phones', fontsize=13, fontweight='bold', color='#FF7B7B', pad=20, loc='left')
ax.set_xticks(x)
ax.set_xticklabels(categories, fontsize=10, fontweight='bold', color='#E6EDF3')
ax.legend(facecolor='#161B22', edgecolor='#30363D', labelcolor='#E6EDF3')
ax.yaxis.grid(True, linestyle='--', alpha=0.2, color='#8B949E')

for bar in rects1:
    h = bar.get_height()
    ax.annotate(f'R$ {h:,.0f}', xy=(bar.get_x() + bar.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, color='#FF8080')

for bar in rects2:
    h = bar.get_height()
    ax.annotate(f'R$ {h:,.0f}', xy=(bar.get_x() + bar.get_width()/2, h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, color='#FFFFFF')

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['left'].set_color('#30363D')
ax.spines['bottom'].set_color('#30363D')

plt.tight_layout()
plt.savefig('/workspace/scratch/capex_vs_opex_eng-english.png', dpi=200, bbox_inches='tight', facecolor='#0D1117')
plt.close()
