import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = "risultati_complessivi"
SUMMARY_IMG_DIR = f"{OUTPUT_DIR}/visual_summary"
os.makedirs(SUMMARY_IMG_DIR, exist_ok=True)

SUMMARY_FILE = f"{OUTPUT_DIR}/benchmark_summary.json"

if not os.path.exists(SUMMARY_FILE):
    raise FileNotFoundError(f"File not found: {SUMMARY_FILE}")

with open(SUMMARY_FILE, "r") as f:
    data = json.load(f)

p1 = data["pipeline_1_fec"]
p2 = data["pipeline_2_aead"]
attacks = list(p1.keys())
first_att = attacks[0]
maps = list(p1[first_att].keys())


def clean_val(v):
    if v is None or np.isinf(v) or np.isnan(v):
        return 0.0
    return float(v)


def annotate_bars(ax, bars, fmt="{:.1f}", fontsize=7.5):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 2),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


width = 0.35

# 1. DETAILED TRIPLE HISTOGRAMS (PSNR, MSE, BER): one figure per pipeline and attack
for att in attacks:
    for pipe_key, pipe_name, pipe_data in [
        ("p1", "Pipeline 1 (FEC)", p1),
        ("p2", "Pipeline 2 (AEAD)", p2),
    ]:
        maps_list = list(pipe_data[att].keys())
        psnr_vals = [clean_val(pipe_data[att][m]["psnr"]) for m in maps_list]
        mse_vals = [clean_val(pipe_data[att][m]["mse"]) for m in maps_list]
        ber_vals = [clean_val(pipe_data[att][m]["ber"]) for m in maps_list]

        fig, axes = plt.subplots(3, 1, figsize=(10.5, 12.5), dpi=120)
        fig.suptitle(
            f"Detailed Metrics - {pipe_name}\nAttack: {att.replace('_', ' ').title()}",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )

        bars1 = axes[0].bar(maps_list, psnr_vals, color="#1f77b4" if pipe_key == "p1" else "#ff7f0e")
        axes[0].set_xlabel("Chaotic Map", fontweight="bold")
        axes[0].set_ylabel("PSNR (dB)", fontweight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].tick_params(axis="x", labelrotation=25)
        annotate_bars(axes[0], bars1, fmt="{:.1f} dB", fontsize=7.5)

        bars2 = axes[1].bar(maps_list, mse_vals, color="#2ca02c" if pipe_key == "p1" else "#d62728")
        axes[1].set_xlabel("Chaotic Map", fontweight="bold")
        axes[1].set_ylabel("MSE (gray levels^2)", fontweight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].tick_params(axis="x", labelrotation=25)
        annotate_bars(axes[1], bars2, fmt="{:.1f}", fontsize=7.5)

        bars3 = axes[2].bar(maps_list, ber_vals, color="#9467bd" if pipe_key == "p1" else "#8c564b")
        axes[2].set_xlabel("Chaotic Map", fontweight="bold")
        axes[2].set_ylabel("BER (%)", fontweight="bold")
        axes[2].grid(True, linestyle="--", alpha=0.6)
        axes[2].tick_params(axis="x", labelrotation=25)
        annotate_bars(axes[2], bars3, fmt="{:.1f}%", fontsize=7.5)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(f"{SUMMARY_IMG_DIR}/istogramma_dettaglio_triplo_{pipe_key}_{att}.png")
        plt.close()

# 2. COMPARATIVE HISTOGRAM: Mean PSNR across attacks
psnr_p1_att = [np.mean([clean_val(p1[a][m]["psnr"]) for m in maps]) for a in attacks]
psnr_p2_att = [np.mean([clean_val(p2[a][m]["psnr"]) for m in maps]) for a in attacks]

x = np.arange(len(attacks))

fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=120)
bars_p1_att = ax.bar(x - width / 2, psnr_p1_att, width, label="Pipeline 1 (FEC)", color="#1f77b4")
bars_p2_att = ax.bar(x + width / 2, psnr_p2_att, width, label="Pipeline 2 (AEAD)", color="#ff7f0e")
ax.set_xticks(x)
ax.set_xticklabels([a.replace("_", " ").title() for a in attacks])
ax.set_xlabel("Channel Attack Type")
ax.set_ylabel("Mean PSNR (dB)")
ax.set_title("Performance Comparison: Mean PSNR Across Attacks")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.6)
annotate_bars(ax, bars_p1_att, fmt="{:.2f} dB", fontsize=8)
annotate_bars(ax, bars_p2_att, fmt="{:.2f} dB", fontsize=8)
plt.tight_layout()
plt.savefig(f"{SUMMARY_IMG_DIR}/confronto_pipeline_per_attacco.png")
plt.close()

# 3. GLOBAL METRICS HISTOGRAM
tot_psnr_p1 = np.mean([clean_val(p1[a][m]["psnr"]) for a in attacks for m in maps])
tot_psnr_p2 = np.mean([clean_val(p2[a][m]["psnr"]) for a in attacks for m in maps])
tot_ber_p1 = np.mean([clean_val(p1[a][m]["ber"]) for a in attacks for m in maps])
tot_ber_p2 = np.mean([clean_val(p2[a][m]["ber"]) for a in attacks for m in maps])
tot_mse_p1 = np.mean([clean_val(p1[a][m]["mse"]) for a in attacks for m in maps])
tot_mse_p2 = np.mean([clean_val(p2[a][m]["mse"]) for a in attacks for m in maps])

metrics_comp = ["Mean PSNR (dB)", "Mean MSE (gray levels^2)", "Mean BER (%)"]
vals_p1 = [tot_psnr_p1, tot_mse_p1, tot_ber_p1]
vals_p2 = [tot_psnr_p2, tot_mse_p2, tot_ber_p2]

x_eff = np.arange(len(metrics_comp))
fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=120)
bars_g1 = ax.bar(x_eff - width / 2, vals_p1, width, label="Pipeline 1 (FEC)", color="#2ca02c")
bars_g2 = ax.bar(x_eff + width / 2, vals_p2, width, label="Pipeline 2 (AEAD)", color="#d62728")
ax.set_xticks(x_eff)
ax.set_xticklabels(metrics_comp)
ax.set_xlabel("Evaluation Metric")
ax.set_ylabel("Metric Value (native units)")
ax.set_title("Global Comparison of Quality and Integrity Metrics")
ax.legend()
ax.grid(True, linestyle="--", alpha=0.6)
annotate_bars(ax, bars_g1, fmt="{:.2f}", fontsize=8)
annotate_bars(ax, bars_g2, fmt="{:.2f}", fontsize=8)
plt.tight_layout()
plt.savefig(f"{SUMMARY_IMG_DIR}/istogramma_metriche_globali.png")
plt.close()

print(f"graphics.py completed successfully: plots saved in {SUMMARY_IMG_DIR}")