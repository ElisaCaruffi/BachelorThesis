import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Definizione delle directory di output e input sotto la cartella madre richiesta
OUTPUT_DIR = "risultati_complessivi"
SUMMARY_IMG_DIR = f"{OUTPUT_DIR}/visual_summary"
os.makedirs(SUMMARY_IMG_DIR, exist_ok=True)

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

width = 0.35

# 1. ISTOGRAMMI DETTAGLIATI PSNR: 1 per ogni pipeline per ogni attacco (Totale 6 grafici)
for att in attacks:
    for pipe_key, pipe_name, pipe_data in [("p1", "Pipeline 1 (FEC)", p1), ("p2", "Pipeline 2 (AEAD)", p2)]:
        psnr_values = [sanitize(pipe_data[att][m]["psnr"]) for m in maps]
        
        plt.figure(figsize=(10, 5), dpi=120)
        bars = plt.bar(maps, psnr_values, color="#1f77b4" if pipe_key=="p1" else "#ff7f0e")
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("PSNR (dB)")
        plt.title(f"PSNR per ciascuna Mappa Caotica - {pipe_name}\nAttacco: {att.replace('_', ' ').capitalize()}")
        plt.grid(True, linestyle="--", alpha=0.6)
        
        # Aggiunta dei valori sopra le barre per leggibilità
        for bar in bars:
            height = bar.get_height()
            plt.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)
                        
        plt.tight_layout()
        plt.savefig(f"{SUMMARY_IMG_DIR}/istogramma_psnr_{pipe_key}_{att}.png")
        plt.close()

# 2. ISTOGRAMMA COMPARATIVO: Quale pipeline è andata meglio per ogni attacco (PSNR medio)
psnr_p1_att = [np.mean([sanitize(p1[a][m]["psnr"]) for m in maps]) for a in attacks]
psnr_p2_att = [np.mean([sanitize(p2[a][m]["psnr"]) for m in maps]) for a in attacks]

x = np.arange(len(attacks))

plt.figure(figsize=(9, 5), dpi=120)
plt.bar(x - width/2, psnr_p1_att, width, label="Pipeline 1 (FEC)", color="#1f77b4")
plt.bar(x + width/2, psnr_p2_att, width, label="Pipeline 2 (AEAD)", color="#ff7f0e")
plt.xticks(x, [a.replace("_", " ").capitalize() for a in attacks])
plt.ylabel("PSNR Medio (dB)")
plt.title("Confronto Prestazionale: Quale Pipeline performa meglio per ciascun attacco")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"{SUMMARY_IMG_DIR}/confronto_pipeline_per_attacco.png")
plt.close()

# 3. ISTOGRAMMA GLOBALE DELLE METRICHE SIGNIFICATIVE (Senza tabelle)
tot_psnr_p1 = np.mean([sanitize(p1[a][m]["psnr"]) for a in attacks for m in maps])
tot_psnr_p2 = np.mean([sanitize(p2[a][m]["psnr"]) for a in attacks for m in maps])
tot_ber_p1 = np.mean([p1[a][m]["ber"] for a in attacks for m in maps])
tot_ber_p2 = np.mean([p2[a][m]["ber"] for a in attacks for m in maps])
tot_mse_p1 = np.mean([p1[a][m]["mse"] for a in attacks for m in maps])
tot_mse_p2 = np.mean([p2[a][m]["mse"] for a in attacks for m in maps])

metrics_comp = ["PSNR Medio (dB)", "MSE Medio", "BER Medio (%)"]
vals_p1 = [tot_psnr_p1, tot_mse_p1, tot_ber_p1]
vals_p2 = [tot_psnr_p2, tot_mse_p2, tot_ber_p2]

x_eff = np.arange(len(metrics_comp))
plt.figure(figsize=(8, 5), dpi=120)
plt.bar(x_eff - width/2, vals_p1, width, label="Pipeline 1 (FEC)", color="#2ca02c")
plt.bar(x_eff + width/2, vals_p2, width, label="Pipeline 2 (AEAD)", color="#d62728")
plt.xticks(x_eff, metrics_comp)
plt.title("Confronto Globale delle Metriche di Qualità e Integrità")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig(f"{SUMMARY_IMG_DIR}/istogramma_metriche_globali.png")
plt.close()

print(f"Script graphics.py eseguito con successo: tutti i grafici sono stati salvati in {SUMMARY_IMG_DIR}")
