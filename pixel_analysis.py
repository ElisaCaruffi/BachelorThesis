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

# Organizzazione all'interno della cartella madre richiesta
OUTPUT_DIR = "risultati_complessivi"
ANALYSIS_DIR = f"{OUTPUT_DIR}/pixel_analysis"
os.makedirs(ANALYSIS_DIR, exist_ok=True)

DATASET_PATHS = [
    "dataset/ssdd/JPEGImages_ssdd/JPEGImages_ssdd",
    "dataset/sentinel/River/River"
]

def load_sample_images(limit=10):
    """Carica un campione di 10 immagini multiple dalle cartelle del dataset."""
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
            images.append((os.path.basename(f), arr))
        except Exception:
            pass
            
    if not images:
        y, x = np.ogrid[:256, :256]
        synth = ((np.sin(x/12.0) + np.cos(y/12.0)) * 60 + 128).astype(np.uint8)
        images.append(("synthetic_test.png", synth))
        
    return images

def compute_adjacent_correlation(img, num_samples=3000):
    """Calcola il coefficiente di correlazione adiacente in direzione Orizzontale, Verticale e Diagonale."""
    img_f = img.astype(np.float64)
    
    x1 = img_f[:, :-1].flatten()
    x2 = img_f[:, 1:].flatten()
    
    y1 = img_f[:-1, :].flatten()
    y2 = img_f[1:, :].flatten()
    
    d1 = img_f[:-1, :-1].flatten()
    d2 = img_f[1:, 1:].flatten()
    
    def corr(a, b):
        if len(a) > num_samples:
            idx = np.random.choice(len(a), num_samples, replace=False)
            a, b = a[idx], b[idx]
        cov = np.mean((a - np.mean(a)) * (b - np.mean(b)))
        std_a = np.std(a)
        std_b = np.std(b)
        if std_a == 0 or std_b == 0:
            return 0.0
        return float(cov / (std_a * std_b))

    return {
        "horizontal": corr(x1, x2),
        "vertical": corr(y1, y2),
        "diagonal": corr(d1, d2)
    }

def main():
    print("=== AVVIO ANALISI PIXEL: CORRELAZIONE E HEATMAPS ===")
    
    # 1. Caricamento di un campione di 10 immagini
    dataset = load_sample_images(limit=10)
    print(f"Immagini caricate per l'analisi statistica: {len(dataset)}")
    
    # Mappa caotica rappresentativa
    sbox = chaotic_map.logistic_map()
    key = secrets.token_bytes(16)
    engine = AES(key, sbox)
    
    # 2. Calcolo della correlazione adiacente su 10 immagini (Plaintext vs Ciphertext)
    plain_h, plain_v, plain_d = [], [], []
    cipher_h, cipher_v, cipher_d = [], [], []
    
    for filename, img in dataset:
        c_arr, _ = engine.encrypt_image(img)
        c_vis = c_arr[:img.size].reshape(img.shape)
        
        corr_p = compute_adjacent_correlation(img)
        corr_c = compute_adjacent_correlation(c_vis)
        
        plain_h.append(corr_p['horizontal'])
        plain_v.append(corr_p['vertical'])
        plain_d.append(corr_p['diagonal'])
        
        cipher_h.append(corr_c['horizontal'])
        cipher_v.append(corr_c['vertical'])
        cipher_d.append(corr_c['diagonal'])
        
    mean_corr_plain = {
        "horizontal": np.mean(plain_h),
        "vertical": np.mean(plain_v),
        "diagonal": np.mean(plain_d)
    }
    mean_corr_cipher = {
        "horizontal": np.mean(cipher_h),
        "vertical": np.mean(cipher_v),
        "diagonal": np.mean(cipher_d)
    }
    
    print("\n" + "="*50)
    print(" RISULTATI COEFFICIENTI DI CORRELAZIONE ADIACENTE (su 10 immagini) ")
    print("="*50)
    print(f"{'Direzione':<15} | {'Plaintext (Media)':<18} | {'Ciphertext (Media)':<18}")
    print("-" * 57)
    print(f"{'Orizzontale':<15} | {mean_corr_plain['horizontal']:<18.4f} | {mean_corr_cipher['horizontal']:<18.4f}")
    print(f"{'Verticale':<15} | {mean_corr_plain['vertical']:<18.4f} | {mean_corr_cipher['vertical']:<18.4f}")
    print(f"{'Diagonale':<15} | {mean_corr_plain['diagonal']:<18.4f} | {mean_corr_cipher['diagonal']:<18.4f}")
    print("="*50 + "\n")

    # Salvataggio grafico barre correlazione con etichette esatte
    dirs = ["Orizzontale", "Verticale", "Diagonale"]
    vals_p = [mean_corr_plain['horizontal'], mean_corr_plain['vertical'], mean_corr_plain['diagonal']]
    vals_c = [mean_corr_cipher['horizontal'], mean_corr_cipher['vertical'], mean_corr_cipher['diagonal']]
    
    x = np.arange(len(dirs))
    width = 0.35
    
    plt.figure(figsize=(9, 5), dpi=120)
    bars_p = plt.bar(x - width/2, vals_p, width, label="Plaintext", color="#1f77b4")
    bars_c = plt.bar(x + width/2, vals_c, width, label="Ciphertext", color="#d62728")
    
    plt.xticks(x, dirs)
    plt.ylabel("Coefficiente di Correlazione Medio")
    plt.title("Confronto Correlazione Adiacente (Plaintext vs Ciphertext)")
    plt.legend(loc='upper right')
    plt.grid(True, linestyle="--", alpha=0.6)
    
    # Aggiunta delle etichette con i valori esatti sopra le barre
    plt.bar_label(bars_p, fmt='%.3f', padding=3, fontsize=9)
    plt.bar_label(bars_c, fmt='%.4f', padding=3, fontsize=8)
    
    plt.ylim(min(0, min(vals_c) - 0.05), 1.05)
    plt.tight_layout()
    plt.savefig(f"{ANALYSIS_DIR}/correlation_comparison.png")
    plt.close()

    # 3. Generazione dell'unica immagine con tutte e 6 le Heatmaps (3 attacchi x 2 pipeline)
    print("Generazione della griglia unificata con le 6 Heatmaps...")
    img_name, test_img = dataset[0]
    
    attack_configs = {
        "Speckle Attack": lambda arr: speckle(arr, 0.01, 0.003),
        "Gaussian Attack": lambda arr: gaussian(arr, 0.0, 0.003, 0.003),
        "Salt & Pepper Attack": lambda arr: salt_and_pepper(arr, 0.003)
    }
    
    fig, axes = plt.subplots(3, 2, figsize=(10, 14), dpi=120)
    fig.suptitle("Confronto Heatmaps di Residuo Errore (Tutte le Pipeline e Attacchi)", fontsize=14, y=0.98)
    
    col_titles = ["Pipeline 1 (FEC + Filtro Spaziale)", "Pipeline 2 (AEAD + Inpainting)"]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for idx, (att_name, att_fn) in enumerate(attack_configs.items()):
        # --- SIMULAZIONE PIPELINE 1 (FEC) ---
        c_arr, orig_shape = engine.encrypt_image(test_img)
        c_bytes = c_arr.tobytes()
        
        fec = NativeSatFEC(32)
        tx_fec = fec.encode(c_bytes)
        tx_stream, orig_len, pad_len = fec.interleave(tx_fec)
        tx_mat = np.frombuffer(tx_stream, dtype=np.uint8).reshape(-1, 16)
        
        rx_mat_p1 = att_fn(tx_mat)
        rx_stream = rx_mat_p1.flatten().tobytes()
        rx_deinterleaved = fec.deinterleave(rx_stream, orig_len, pad_len)
        recovered_c_bytes = fec.decode(rx_deinterleaved)[:len(c_bytes)]
        
        c_rec_arr = np.frombuffer(recovered_c_bytes, dtype=np.uint8)
        dec_p1 = engine.decrypt_image(c_rec_arr, orig_shape)
        final_p1 = filters.median_defense(dec_p1)

        # --- SIMULAZIONE PIPELINE 2 (AEAD + Inpainting) ---
        aead = TiledAEAD(key, sbox, 16)
        tiles, full_shape = aead.encrypt_and_tag(test_img)
        
        attacked_tiles = []
        for t in tiles:
            c_tile_arr = np.frombuffer(t["cipher_bytes"], dtype=np.uint8).reshape(-1, 16)
            c_att = att_fn(c_tile_arr).flatten().tobytes()
            attacked_tiles.append({
                "r_start": t["r_start"], "r_end": t["r_end"],
                "c_start": t["c_start"], "c_end": t["c_end"],
                "shape": t["shape"], "cipher_bytes": c_att, "tag": t["tag"]
            })
            
        raw_decrypted, missing_mask, stats = aead.verify_and_decrypt(attacked_tiles, full_shape)
        final_p2 = filters.inpaint_tiles_defense(raw_decrypted, missing_mask, 16)

        # Calcolo mappe di differenza assoluta (Heatmaps)
        diff_p1 = np.abs(test_img.astype(np.float32) - final_p1.astype(np.float32))
        diff_p2 = np.abs(test_img.astype(np.float32) - final_p2.astype(np.float32))

        # Plot Pipeline 1 (Colonna 0)
        axes[idx, 0].imshow(diff_p1, cmap='hot', interpolation='nearest', vmin=0, vmax=255)
        axes[idx, 0].set_ylabel(att_name, fontsize=10, fontweight="bold")
        axes[idx, 0].set_xticks([])
        axes[idx, 0].set_yticks([])
        
        # Plot Pipeline 2 (Colonna 1)
        axes[idx, 1].imshow(diff_p2, cmap='hot', interpolation='nearest', vmin=0, vmax=255)
        axes[idx, 1].set_xticks([])
        axes[idx, 1].set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{ANALYSIS_DIR}/heatmaps_all_6_comparison.png")
    plt.close()

    print(f"Analisi completata con successo! I file generati si trovano in: {ANALYSIS_DIR}")

if __name__ == "__main__":
    main()
