import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("docs/assets", exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CBD5E1'
plt.rcParams['axes.linewidth'] = 0.9

# ------------------------------------------------------------------
# Chart 1: Differential Privacy Trade-off (AUC-PR vs Leakage across z)
# Exact values from results/tables/dp_tradeoff.md
# ------------------------------------------------------------------
z_labels = ['No DP', '0.0', '0.003', '0.01', '0.03', '0.1', '1.0\n(ε=82.9)', '3.0\n(ε=18.8)', '10.0\n(ε=4.69)']
x = np.arange(len(z_labels))

hai21_aucpr = [0.548, 0.542, 0.540, 0.518, 0.529, 0.483, 0.203, 0.094, 0.025]
hai21_cos   = [0.678, 0.664, 0.660, 0.607, 0.515, 0.508, 0.504, 0.503, 0.503]
hai21_jac   = [0.683, 0.676, 0.665, 0.624, 0.570, 0.515, 0.478, 0.498, 0.512]

bat_aucpr   = [0.704, 0.717, 0.719, 0.723, 0.683, 0.414, 0.332, 0.161, 0.146]
bat_cos     = [0.647, 0.646, 0.629, 0.596, 0.506, 0.502, 0.501, 0.501, 0.500]
bat_jac     = [0.691, 0.688, 0.688, 0.696, 0.706, 0.508, 0.470, 0.519, 0.495]

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=300, sharey=False)

for ax, title, aucpr, cos, jac, priv_ref in [
    (axes[0], "HAI 21.03 (GRU + FedAvg + Client-Level DP)", hai21_aucpr, hai21_cos, hai21_jac, 0.407),
    (axes[1], "BATADAL (GRU + FedAvg + Client-Level DP)", bat_aucpr, bat_cos, bat_jac, 0.700),
]:
    ax.plot(x, aucpr, marker='o', linewidth=2.3, color='#0F4C81', label='Detection AUC-PR')
    ax.plot(x, cos, marker='s', linestyle='--', linewidth=1.8, color='#C0392B', label='Upload Cosine Loop-AUC')
    ax.plot(x, jac, marker='^', linestyle='-.', linewidth=1.8, color='#D97706', label='Jacobian Query (Aggregate)')
    ax.axhline(0.50, color='#64748B', linestyle=':', linewidth=1.2, label='Chance Leakage (0.50)')
    ax.axhline(priv_ref, color='#15803D', linestyle='--', linewidth=1.3, alpha=0.85, label=f'FedPG (Private, AUC-PR={priv_ref:.3f})')
    ax.set_title(title, fontsize=10.5, fontweight='bold', color='#0F172A', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(z_labels, fontsize=7.8)
    ax.set_xlabel("Noise Multiplier z (and Privacy Budget ε, δ=1e-5)", fontsize=8.8, color='#334155')
    ax.set_ylabel("Score (AUC-PR / Loop-AUC)", fontsize=8.8, color='#334155')
    ax.set_ylim(-0.02, 0.82)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(fontsize=7.2, loc='lower left', framealpha=0.92)

plt.tight_layout()
plt.savefig("docs/assets/fig_dp_tradeoff.png", dpi=300, bbox_inches='tight')
plt.close()

# ------------------------------------------------------------------
# Chart 2: Residual Forecast Experiment (Failing Sites vs AUC-PR)
# Exact values from results/tables/revision_residual.md
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300)

labels = ['HAI 21.03\nGRU FedPG', 'HAI 21.03\nGRU Local', 'HAI 21.03\nGRU-PG FedPG',
          'HAI 23.05\nGRU FedPG', 'HAI 23.05\nGRU Local', 'HAI 23.05\nGRU-PG FedPG']
x2 = np.arange(len(labels))
width = 0.36

# Failing sites (%)
no_res_fail = [6/18*100, 9/18*100, 9/18*100, 8/24*100, 11/24*100, 11/24*100]
with_res_fail = [0, 0, 0, 0, 0, 0]

# AUC-PR
no_res_auc = [0.392, 0.348, 0.357, 0.224, 0.216, 0.205]
with_res_auc = [0.248, 0.283, 0.273, 0.221, 0.231, 0.224]

ax1 = axes[0]
b1 = ax1.bar(x2 - width/2, no_res_fail, width, color='#DC2626', alpha=0.88, label='Without Residual Forecast')
b2 = ax1.bar(x2 + width/2, with_res_fail, width, color='#16A34A', alpha=0.90, label='With Residual Forecast')
for rect, val in zip(b1, no_res_fail):
    ax1.text(rect.get_x() + rect.get_width()/2, val + 1.5, f'{val:.0f}%', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#991B1B')
for rect in b2:
    ax1.text(rect.get_x() + rect.get_width()/2, 1.5, '0%', ha='center', va='bottom', fontsize=7.5, fontweight='bold', color='#166534')
ax1.set_title("(a) Calibration Failure Rate (Sites with FPR > 0.20)", fontsize=10, fontweight='bold', color='#0F172A', pad=8)
ax1.set_xticks(x2)
ax1.set_xticklabels(labels, fontsize=7.5)
ax1.set_ylabel("% of Failing Sites (seed × client)", fontsize=8.8)
ax1.set_ylim(0, 62)
ax1.grid(True, axis='y', linestyle='--', alpha=0.35)
ax1.legend(fontsize=7.8, loc='upper right')

ax2 = axes[1]
b3 = ax2.bar(x2 - width/2, no_res_auc, width, color='#64748B', alpha=0.85, label='Without Residual Forecast')
b4 = ax2.bar(x2 + width/2, with_res_auc, width, color='#0F4C81', alpha=0.90, label='With Residual Forecast')
for rect, val in zip(b3, no_res_auc):
    ax2.text(rect.get_x() + rect.get_width()/2 - 0.02, val + 0.008, f'{val:.3f}', ha='center', va='bottom', fontsize=6.6, color='#334155')
for rect, val in zip(b4, with_res_auc):
    ax2.text(rect.get_x() + rect.get_width()/2 + 0.02, val + 0.008, f'{val:.3f}', ha='center', va='bottom', fontsize=6.6, fontweight='bold', color='#0F4C81')
ax2.set_title("(b) Detection AUC-PR Cost of Residual Forecasting", fontsize=10, fontweight='bold', color='#0F172A', pad=8)
ax2.set_xticks(x2)
ax2.set_xticklabels(labels, fontsize=7.5)
ax2.set_ylabel("AUC-PR (3 seeds mean)", fontsize=8.8)
ax2.set_ylim(0, 0.46)
ax2.grid(True, axis='y', linestyle='--', alpha=0.35)
ax2.legend(fontsize=7.8, loc='upper right')

plt.tight_layout()
plt.savefig("docs/assets/fig_residual_effect.png", dpi=300, bbox_inches='tight')
plt.close()
print("Charts generated successfully in docs/assets/")
