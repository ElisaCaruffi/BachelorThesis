import json
import os
import numpy as np
import matplotlib.pyplot as plt

OUTPUT_DIR = "risultati_benchmark"
SUMMARY_FILE = f"{OUTPUT_DIR}/benchmark_summary.json"

if not os.path.exists(SUMMARY_FILE):
    raise FileNotFoundError(f"Esegui prima benchmark.py! File non trovato: {SUMMARY_FILE}")

with open(SUMMARY_FILE, "r") as f:
    data = json.load(f)

p1 = data["pipeline_1_fec"]
p2 = data["pipeline_2_aead"]
attacks = list(p1.keys())
maps = list(p1[attacks[0]].keys())

# Normalizza valori di PSNR infiniti (quando MSE = 0) per consentire il plotting corretto
def sanitize_psnr(val, cap=100.0):
    if np.isinf(val) or val is None or val > cap:
        return cap
    return float(val)

# ---------------------------------------------------------------------------
# GRAFICO 1: CONFRONTO CATEGORIE 1D vs 2D vs 3D (BARPLOT RAGGRUPPATO)
# ---------------------------------------------------------------------------
categories = ["1D", "2D", "3D"]
cat_psnr_p1 = {c: [] for c in categories}
cat_psnr_p2 = {c: [] for c in categories}

for att in attacks:
    for m, vals in p1[att].items():
        cat_psnr_p1[vals["category"]].append(sanitize_psnr(vals["psnr"]))
    for m, vals in p2[att].items():
        cat_psnr_p2[vals["category"]].append(sanitize_psnr(vals["psnr"]))

means_p1 = [np.mean(cat_psnr_p1[c]) for c in categories]
means_p2 = [np.mean(cat_psnr_p2[c]) for c in categories]

x = np.arange(len(categories))
width = 0.35

plt.figure(figsize=(8, 5), dpi=130)
plt.bar(x - width/2, means_p1, width, label="Pipeline 1 (FEC + Interleaving)", color="#1f77b4")
plt.bar(x + width/2, means_p2, width, label="Pipeline 2 (Tiled AEAD + Inpainting)", color="#ff7f0e")
plt.ylabel("PSNR Medio (dB)")
plt.title("Resilienza per Famiglia Dimensionale (1D vs 2D vs 3D)")
plt.xticks(x, ["1D (Scalari)", "2D (Planari)", "3D (Attrattori)"])
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/grafico1_categorie_dimensionali.png")
plt.close()

# ---------------------------------------------------------------------------
# GRAFICO 2: RANKING DELLE 10 MAPPE SOTTO CIASCUN ATTACCO (PIPELINE 2)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=120, sharey=True)
for idx, att in enumerate(attacks):
    psnr_vals = [sanitize_psnr(p2[att][m]["psnr"]) for m in maps]
    sorted_indices = np.argsort(psnr_vals)
    sorted_maps = [maps[i] for i in sorted_indices]
    sorted_psnr = [psnr_vals[i] for i in sorted_indices]
    
    colors = [
        "#2ca02c" if p2[att][m]["category"] == "2D" else 
        "#1f77b4" if p2[att][m]["category"] == "1D" else 
        "#d62728"
        for m in sorted_maps
    ]
    axes[idx].barh(sorted_maps, sorted_psnr, color=colors)
    axes[idx].set_title(f"Attacco: {att.replace('_', ' ').capitalize()}")
    axes[idx].set_xlabel("PSNR (dB)")
    axes[idx].grid(axis="x", linestyle="--", alpha=0.6)

plt.suptitle("Ranking Individuale Mappe Caotiche (Verde: 2D, Blu: 1D, Rosso: 3D)", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/grafico2_ranking_mappe.png")
plt.close()

# ---------------------------------------------------------------------------
# GRAFICO 3: DANNOSITÀ DEGLI ATTACCHI A CONFRONTO (MSE MEDIO)
# ---------------------------------------------------------------------------
att_mse_p1 = [np.mean([p1[att][m]["mse"] for m in maps]) for att in attacks]
att_mse_p2 = [np.mean([p2[att][m]["mse"] for m in maps]) for att in attacks]

x = np.arange(len(attacks))
plt.figure(figsize=(8, 5), dpi=130)
plt.bar(x - width/2, att_mse_p1, width, label="Pipeline 1 (FEC)", color="#2ca02c")
plt.bar(x + width/2, att_mse_p2, width, label="Pipeline 2 (AEAD)", color="#d62728")
plt.ylabel("Errore Quadratico Medio (MSE)")
plt.title("Severità del Danno Residuo per Tipologia di Attacco")
plt.xticks(x, [a.replace("_", " ").capitalize() for a in attacks])
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/grafico3_severita_attacchi.png")
plt.close()

# ---------------------------------------------------------------------------
# GRAFICO 4: DIVERGENZA ARCHITETTURALE (PIPELINE 1 vs PIPELINE 2)
# ---------------------------------------------------------------------------
p1_overall_psnr = [sanitize_psnr(p1[att][m]["psnr"]) for att in attacks for m in maps]
p2_overall_psnr = [sanitize_psnr(p2[att][m]["psnr"]) for att in attacks for m in maps]
p1_overall_ber = [p1[att][m]["ber"] for att in attacks for m in maps]
p2_overall_ber = [p2[att][m]["ber"] for att in attacks for m in maps]

plt.figure(figsize=(8, 6), dpi=130)
plt.scatter(p1_overall_ber, p1_overall_psnr, color="#1f77b4", s=60, alpha=0.8, label="Pipeline 1 (FEC + Interleaving)")
plt.scatter(p2_overall_ber, p2_overall_psnr, color="#ff7f0e", s=60, alpha=0.8, marker="^", label="Pipeline 2 (Tiled AEAD)")
plt.xlabel("Bit Error Rate Watermark Forense (%)")
plt.ylabel("Qualità Ricostruzione Visiva PSNR (dB)")
plt.title("Trade-off Sicurezza Forense vs Ripristino Immagine")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/grafico4_tradeoff_pipeline.png")
plt.close()

print(f"Grafici scientifici generati con successo in: {OUTPUT_DIR}/")
