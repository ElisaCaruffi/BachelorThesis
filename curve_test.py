import os
import glob
import secrets
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from aes import AES
import chaotic_map
from fec_channel import NativeSatFEC
from aead import TiledAEAD
import filters
from attacks import speckle, salt_and_pepper, gaussian
from metrics import psnr

OUTPUT_DIR = "risultati_benchmark"
STRESS_DIR = f"{OUTPUT_DIR}/stress_tests"
os.makedirs(STRESS_DIR, exist_ok=True)

DATASET_PATHS = [
    "dataset/ssdd/JPEGImages_ssdd/JPEGImages_ssdd",
    "dataset/sentinel/River/River"
]

def load_sample_images(limit=20):
    """Carica un campione di 20 immagini per lo stress test."""
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.bmp")
    files = []
    for path in DATASET_PATHS:
        if os.path.exists(path):
            for ext in exts:
                files.extend(glob.glob(os.path.join(path, ext)))
    images = []
    for f in sorted(files)[:limit]:
        try:
            arr = mpimg.imread(f)
            if arr.dtype == np.float32 or arr.dtype == np.float64:
                arr = (arr * 255).astype(np.uint8)
            if arr.ndim == 3:
                arr = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)
            images.append(arr)
        except Exception:
            pass
    if not images:
        y, x = np.ogrid[:256, :256]
        synth = ((np.sin(x/12.0) + np.cos(y/12.0)) * 60 + 128).astype(np.uint8)
        images.append(synth)
    return images

def main():
    print("=== AVVIO STRESS TEST: CURVE DI ROTTURA AL VARIARE DI p ===")
    
    images = load_sample_images(limit=20)
    print(f"Immagini caricate per lo stress test: {len(images)}")
    
    sbox = chaotic_map.logistic_map()
    key = secrets.token_bytes(16)
    engine = AES(key, sbox)
    
    # Livelli di rumore p da testare (in percentuale, es. 0.0% fino al 3.0%)
    # Nota: passiamo il valore diviso per 100 alle funzioni d'attacco se richiedono la frazione (es. 0.003 = 0.3%)
    p_levels = [0.0, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0]
    
    attacks = {
        "Speckle": lambda arr, p_val: speckle(arr, 0.01, p_val / 100.0),
        "Gaussian": lambda arr, p_val: gaussian(arr, 0.0, 0.003, p_val / 100.0),
        "Salt & Pepper": lambda arr, p_val: salt_and_pepper(arr, p_val / 100.0)
    }
    
    results = {
        "Speckle": {"p1": [], "p2": []},
        "Gaussian": {"p1": [], "p2": []},
        "Salt & Pepper": {"p1": [], "p2": []}
    }
    
    # Esecuzione dei test per ciascun livello di p
    for att_name, att_fn in attacks.items():
        print(f"\nElaborazione attacco: {att_name}...")
        psnr_p1_levels = []
        psnr_p2_levels = []
        
        for p in p_levels:
            p1_scores = []
            p2_scores = []
            
            for img in images:
                # --- PIPELINE 1 (FEC) ---
                c_arr, orig_shape = engine.encrypt_image(img)
                c_bytes = c_arr.tobytes()
                
                fec = NativeSatFEC(32)
                tx_fec = fec.encode(c_bytes)
                tx_stream, orig_len, pad_len = fec.interleave(tx_fec)
                tx_mat = np.frombuffer(tx_stream, dtype=np.uint8).reshape(-1, 16)
                
                if p == 0.0:
                    rx_mat_p1 = tx_mat
                else:
                    rx_mat_p1 = att_fn(tx_mat, p)
                    
                rx_stream = rx_mat_p1.flatten().tobytes()
                rx_deinterleaved = fec.deinterleave(rx_stream, orig_len, pad_len)
                recovered_c_bytes = fec.decode(rx_deinterleaved)[:len(c_bytes)]
                
                c_rec_arr = np.frombuffer(recovered_c_bytes, dtype=np.uint8)
                dec_p1 = engine.decrypt_image(c_rec_arr, orig_shape)
                final_p1 = filters.median_defense(dec_p1) if p > 0 else dec_p1
                p1_scores.append(psnr(img, final_p1))

                # --- PIPELINE 2 (AEAD + Inpainting) ---
                aead = TiledAEAD(key, sbox, 16)
                tiles, full_shape = aead.encrypt_and_tag(img)
                
                attacked_tiles = []
                for t in tiles:
                    c_tile_arr = np.frombuffer(t["cipher_bytes"], dtype=np.uint8).reshape(-1, 16)
                    if p == 0.0:
                        c_att = t["cipher_bytes"]
                    else:
                        c_att = att_fn(c_tile_arr, p).flatten().tobytes()
                    attacked_tiles.append({
                        "r_start": t["r_start"], "r_end": t["r_end"],
                        "c_start": t["c_start"], "c_end": t["c_end"],
                        "shape": t["shape"], "cipher_bytes": c_att, "tag": t["tag"]
                    })
                    
                raw_decrypted, missing_mask, stats = aead.verify_and_decrypt(attacked_tiles, full_shape)
                final_p2 = filters.inpaint_tiles_defense(raw_decrypted, missing_mask, 16)
                p2_scores.append(psnr(img, final_p2))

            mean_p1 = float(np.mean([score for score in p1_scores if not np.isinf(score)]))
            mean_p2 = float(np.mean([score for score in p2_scores if not np.isinf(score)]))
            
            psnr_p1_levels.append(mean_p1)
            psnr_p2_levels.append(mean_p2)
            print(f"  -> p = {p}% | PSNR P1 (FEC): {mean_p1:.2f} dB | PSNR P2 (AEAD): {mean_p2:.2f} dB")
            
        results[att_name]["p1"] = psnr_p1_levels
        results[att_name]["p2"] = psnr_p2_levels

    # Creazione dell'immagine finale con i 6 grafici (3 attacchi, affiancati o in griglia)
    print("\nGenerazione dell'immagine con i grafici delle curve di rottura...")
    fig, axes = plt.subplots(3, 2, figsize=(12, 14), dpi=120)
    fig.suptitle("Curve di Rottura: Degradazione del PSNR al crescere dell'intensità del rumore (p)", fontsize=14, y=0.98)
    
    col_titles = ["Pipeline 1 (FEC + Filtro Spaziale)", "Pipeline 2 (AEAD + Inpainting)"]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight="bold", pad=8)

    row_names = list(attacks.keys())
    for idx, att_name in enumerate(row_names):
        p1_vals = results[att_name]["p1"]
        p2_vals = results[att_name]["p2"]
        
        # Grafico Pipeline 1 (Colonna 0)
        axes[idx, 0].plot(p_levels, p1_vals, marker='o', linestyle='-', color='#1f77b4', linewidth=2, label=f"{att_name} (P1)")
        axes[idx, 0].set_ylabel(f"{att_name}\nPSNR Medio (dB)", fontsize=10, fontweight="bold")
        axes[idx, 0].grid(True, linestyle="--", alpha=0.6)
        axes[idx, 0].set_ylim(0, 50)
        
        # Grafico Pipeline 2 (Colonna 1)
        axes[idx, 1].plot(p_levels, p2_vals, marker='s', linestyle='-', color='#ff7f0e', linewidth=2, label=f"{att_name} (P2)")
        axes[idx, 1].grid(True, linestyle="--", alpha=0.6)
        axes[idx, 1].set_ylim(0, 50)
        
        if idx == 2:
            axes[idx, 0].set_xlabel("Intensità del Rumore p (%)", fontsize=10)
            axes[idx, 1].set_xlabel("Intensità del Rumore p (%)", fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{STRESS_DIR}/breaking_curves_comparison.png")
    plt.close()

    print(f"Stress test completato! Grafico salvato in: {STRESS_DIR}/breaking_curves_comparison.png")

if __name__ == "__main__":
    main()
