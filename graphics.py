import os
import json
import numpy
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
    if numpy.isinf(v) or v is None or v > cap:
        return cap
    return float(v)

width = 0.35

# 1. ISTOGRAMMI DETTAGLIATI (PSNR, MSE, BER): 1 immagine per ogni pipeline per ogni attacco
for att in attacks:
    for pipe_key, pipe_name, pipe_data in [("p1", "Pipeline 1 (FEC)", p1), ("p2", "Pipeline 2 (AEAD)", p2)]:
        maps_list = list(pipe_data[att].keys())
        psnr_vals = [sanitize(pipe_data[att][m]["psnr"]) for m in maps_list]
        mse_vals = [sanitize(pipe_data[att][m]["mse"]) for m in maps_list]
        ber_vals = [sanitize(pipe_data[att][m]["ber"]) for m in maps_list]
        
        # Creazione di una figura con 3 sotto-grafici in verticale (PSNR, MSE, BER)
        fig, axes = plt.subplots(3, 1, figsize=(10, 12), dpi=120)
        fig.suptitle(f"Metriche di Analisi - {pipe_name}\nAttacco: {att.replace('_', ' ').capitalize()}", fontsize=13, fontweight='bold', y=0.98)
        
        # Subplot 1: PSNR
        bars1 = axes[0].bar(maps_list, psnr_vals, color="#1f77b4" if pipe_key=="p1" else "#ff7f0e")
        axes[0].set_ylabel("PSNR (dB)", fontweight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.6)
        axes[0].tick_params(axis='x', labelrotation=25)
        for bar in bars1:
            h = bar.get_height()
            axes[0].annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', fontsize=7)
            
        # Subplot 2: MSE
        bars2 = axes[1].bar(maps_list, mse_vals, color="#2ca02c" if pipe_key=="p1" else "#d62728")
        axes[1].set_ylabel("MSE", fontweight="bold")
        axes[1].grid(True, linestyle="--", alpha=0.6)
        axes[1].tick_params(axis='x', labelrotation=25)
        for bar in bars2:
            h = bar.get_height()
            axes[1].annotate(f'{h:.1f}', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', fontsize=7)
            
        # Subplot 3: BER
        bars3 = axes[2].bar(maps_list, ber_vals, color="#9467bd" if pipe_key=="p1" else "#8c564b")
        axes[2].set_ylabel("BER (%)", fontweight="bold")
        axes[2].grid(True, linestyle="--", alpha=0.6)
        axes[2].tick_params(axis='x', labelrotation=25)
        for bar in bars3:
            h = bar.get_height()
            axes[2].annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 2), textcoords="offset points", ha='center', va='bottom', fontsize=7)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(f"{SUMMARY_IMG_DIR}/istogramma_dettaglio_triplo_{pipe_key}_{att}.png")
        plt.close()

# 2. ISTOGRAMMA COMPARATIVO: Quale pipeline è andata meglio per ogni attacco (PSNR medio)
psnr_p1_att = [numpy.mean([sanitize(p1[a][m]["psnr"]) for m in maps]) for a in attacks]
psnr_p2_att = [numpy.mean([sanitize(p2[a][m]["psnr"]) for m in maps]) for a in attacks]

x = numpy.arange(len(attacks))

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
tot_psnr_p1 = numpy.mean([sanitize(p1[a][m]["psnr"]) for a in attacks for m in maps])
tot_psnr_p2 = numpy.mean([sanitize(p2[a][m]["psnr"]) for a in attacks for m in maps])
tot_ber_p1 = numpy.mean([p1[a][m]["ber"] for a in attacks for m in maps])
tot_ber_p2 = numpy.mean([p2[a][m]["ber"] for a in attacks for m in maps])
tot_mse_p1 = numpy.mean([p1[a][m]["mse"] for a in attacks for m in maps])
tot_mse_p2 = numpy.mean([p2[a][m]["mse"] for a in attacks for m in maps])

metrics_comp = ["PSNR Medio (dB)", "MSE Medio", "BER Medio (%)"]
vals_p1 = [tot_psnr_p1, tot_mse_p1, tot_ber_p1]
vals_p2 = [tot_psnr_p2, tot_mse_p2, tot_ber_p2]

x_eff = numpy.arange(len(metrics_comp))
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
