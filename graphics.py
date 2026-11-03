import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT_DIR = "risultati_benchmark"
SUMMARY_FILE = f"{OUTPUT_DIR}/benchmark_summary.json"

if not os.path.exists(SUMMARY_FILE):
    raise FileNotFoundError(f"File non trovato: {SUMMARY_FILE}")

with open(SUMMARY_FILE, "r") as f:
    data = json.load(f)

p1 = data["pipeline_1_fec"]
p2 = data["pipeline_2_aead"]
attacks = list(p1.keys())
first_att = attacks[0]
maps = list(p1[first_att].keys())

def sanitize(v, cap=100.0):
    if np.isinf(v) or v is None or v > cap:
        return cap
    return float(v)

csv_path = f"{OUTPUT_DIR}/tutte_le_metriche_medie.csv"
with open(csv_path, "w") as f:
    f.write("Pipeline,Attacco,Mappa,Categoria,Entropia,PSNR_dB,MSE,NPCR,UACI,BER\n")
    for pipe_name, pipe_data in [("Pipeline 1 (FEC)", p1), ("Pipeline 2 (AEAD)", p2)]:
        for att in attacks:
            for m in maps:
                vals = pipe_data[att][m]
                f.write(f"{pipe_name},{att},{m},{vals['category']},{vals['entropy']:.4f},{sanitize(vals['psnr']):.2f},{vals['mse']:.4f},{vals['npcr']:.4f},{vals['uaci']:.4f},{vals['ber']:.2f}\n")

# 1. Pipeline migliore per ogni attacco (PSNR)
psnr_p1_att = [np.mean([sanitize(p1[a][m]["psnr"]) for m in maps]) for a in attacks]
psnr_p2_att = [np.mean([sanitize(p2[a][m]["psnr"]) for m in maps]) for a in attacks]

x = np.arange(len(attacks))
width = 0.35

plt.figure(figsize=(9, 5), dpi=120)
plt.bar(x - width/2, psnr_p1_att, width, label="Pipeline 1 (FEC)", color="#1f77b4")
plt.bar(x + width/2, psnr_p2_att, width, label="Pipeline 2 (AEAD)", color="#ff7f0e")
plt.xticks(x, [a.replace("_", " ").capitalize() for a in attacks])
plt.ylabel("PSNR Medio (dB)")
plt.title("Quale Pipeline performa meglio per ciascun attacco")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confronto_pipeline_per_attacco.png")
plt.close()

# 2. Categoria di mappe (1D vs 2D vs 3D) per pipeline
categories = ["1D", "2D", "3D"]
cat_psnr_p1 = {c: [] for c in categories}
cat_psnr_p2 = {c: [] for c in categories}

for a in attacks:
    for m in maps:
        cat_psnr_p1[p1[a][m]["category"]].append(sanitize(p1[a][m]["psnr"]))
        cat_psnr_p2[p2[a][m]["category"]].append(sanitize(p2[a][m]["psnr"]))

mean_cat_p1 = [np.mean(cat_psnr_p1[c]) for c in categories]
mean_cat_p2 = [np.mean(cat_psnr_p2[c]) for c in categories]

x_cat = np.arange(len(categories))
plt.figure(figsize=(8, 5), dpi=120)
plt.bar(x_cat - width/2, mean_cat_p1, width, label="Pipeline 1 (FEC)", color="#2ca02c")
plt.bar(x_cat + width/2, mean_cat_p2, width, label="Pipeline 2 (AEAD)", color="#d62728")
plt.xticks(x_cat, ["1D (Scalari)", "2D (Planari)", "3D (Attrattori)"])
plt.ylabel("PSNR Medio (dB)")
plt.title("Quale categoria di mappe performa meglio nelle due pipeline")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confronto_categorie_mappe.png")
plt.close()

# 3. Efficienza complessiva tra le due pipeline
tot_psnr_p1 = np.mean([sanitize(p1[a][m]["psnr"]) for a in attacks for m in maps])
tot_psnr_p2 = np.mean([sanitize(p2[a][m]["psnr"]) for a in attacks for m in maps])

tot_ber_p1 = np.mean([p1[a][m]["ber"] for a in attacks for m in maps])
tot_ber_p2 = np.mean([p2[a][m]["ber"] for a in attacks for m in maps])

metrics_comp = ["PSNR (dB)", "BER (%)"]
vals_p1 = [tot_psnr_p1, tot_ber_p1]
vals_p2 = [tot_psnr_p2, tot_ber_p2]

x_eff = np.arange(len(metrics_comp))
plt.figure(figsize=(7, 5), dpi=120)
plt.bar(x_eff - width/2, vals_p1, width, label="Pipeline 1 (FEC)", color="#1f77b4")
plt.bar(x_eff + width/2, vals_p2, width, label="Pipeline 2 (AEAD)", color="#ff7f0e")
plt.xticks(x_eff, metrics_comp)
plt.title("Efficienza complessiva tra Pipeline 1 e Pipeline 2")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/efficienza_complessiva_pipeline.png")
plt.close()