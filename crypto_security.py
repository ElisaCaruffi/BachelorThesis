import os
import glob
import json
import secrets
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from aes import AES
import chaotic_map
from metrics import npcr, uaci
from chaotic_advanced import ChaoticAdvancedCrypto

OUTPUT_DIR = "risultati_benchmark"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATASET_PATHS = [
    "dataset/ssdd/JPEGImages_ssdd/JPEGImages_ssdd",
    "dataset/sentinel/River/River"
]

def load_sample_images(limit=10):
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

def test_plaintext_sensitivity():
    print("Esecuzione Test: Sensibilità del Plaintext (10 immagini)...")
    images = load_sample_images(limit=10)
    sbox = chaotic_map.logistic_map()
    key = secrets.token_bytes(16)
    
    npcr_vals = []
    uaci_vals = []
    
    for idx, img in enumerate(images):
        engine1 = AES(key, sbox)
        c1, _ = engine1.encrypt_image(img)
        
        img_modified = img.copy()
        if img_modified.ndim == 2:
            img_modified[0, 0] = (img_modified[0, 0] + 1) % 256
        else:
            img_modified[0, 0, 0] = (img_modified[0, 0, 0] + 1) % 256
            
        engine2 = AES(key, sbox)
        c2, _ = engine2.encrypt_image(img_modified)
        
        npcr_vals.append(npcr(c1, c2))
        uaci_vals.append(uaci(c1, c2))
        
    return {
        "npcr_mean": float(np.mean(npcr_vals)),
        "npcr_std": float(np.std(npcr_vals)),
        "uaci_mean": float(np.mean(uaci_vals)),
        "uaci_std": float(np.std(uaci_vals)),
        "npcr_list": npcr_vals,
        "uaci_list": uaci_vals
    }

def test_key_sensitivity():
    print("Esecuzione Test: Sensibilità della Chiave (5 immagini x 10 chiavi)...")
    images = load_sample_images(limit=5)
    sbox = chaotic_map.logistic_map()
    
    npcr_vals = []
    uaci_vals = []
    
    for img in images:
        for _ in range(10): # 10 variazioni di chiave per immagine
            key1 = secrets.token_bytes(16)
            key2 = bytearray(key1)
            key2[0] ^= 0x01
            key2 = bytes(key2)
            
            engine1 = AES(key1, sbox)
            c1, _ = engine1.encrypt_image(img)
            
            engine2 = AES(key2, sbox)
            c2, _ = engine2.encrypt_image(img)
            
            npcr_vals.append(npcr(c1, c2))
            uaci_vals.append(uaci(c1, c2))
            
    return {
        "npcr_mean": float(np.mean(npcr_vals)),
        "npcr_std": float(np.std(npcr_vals)),
        "uaci_mean": float(np.mean(uaci_vals)),
        "uaci_std": float(np.std(uaci_vals))
    }

def test_sac_sbox():
    print("Esecuzione Test: Strict Avalanche Criterion (SAC) su 10 Mappe Caotiche...")
    maps_dict = {
        "Logistic": chaotic_map.logistic_map,
        "Tent": chaotic_map.tent_map,
        "Chebyshev": chaotic_map.chebyshev_map,
        "Sine": chaotic_map.sine_map,
        "ArnoldCat": chaotic_map.arnold_cat_map,
        "Standard": chaotic_map.standard_map,
        "Henon": chaotic_map.henon_map,
        "Lorenz": chaotic_map.lorenz_system,
        "Chen": chaotic_map.chen_system,
        "Rossler": chaotic_map.rossler_system
    }
    
    sac_results = {}
    for map_name, map_fn in maps_dict.items():
        try:
            sbox = map_fn()
            if not isinstance(sbox, list) or len(sbox) != 256:
                sbox_arr = np.array(sbox).flatten()
                if len(sbox_arr) >= 256:
                    sbox = list(sbox_arr[:256])
                else:
                    sbox = list(np.pad(sbox_arr, (0, 256 - len(sbox_arr)), 'constant')[:256])
            
            bit_flips_count = 0
            total_comparisons = 0
            for val in range(256):
                out1 = sbox[val]
                for bit_pos in range(8):
                    val_flipped = val ^ (1 << bit_pos)
                    out2 = sbox[val_flipped]
                    diff_bits = bin(out1 ^ out2).count("1")
                    bit_flips_count += diff_bits
                    total_comparisons += 8
                    
            sac_probability = float(bit_flips_count / total_comparisons)
            sac_results[map_name] = sac_probability
        except Exception as e:
            sac_results[map_name] = 0.0
            
    return sac_results

def generate_security_charts(p_sens, k_sens, sac_data):
    print("Generazione dei grafici in immagini PNG...")
    
    # 1. Grafico Sensibilità Plaintext (NPCR & UACI per immagine)
    plt.figure(figsize=(8, 4), dpi=120)
    x = np.arange(len(p_sens["npcr_list"]))
    plt.plot(x, p_sens["npcr_list"], marker='o', label="NPCR (%)", color="#1f77b4")
    plt.axhline(99.61, color='r', linestyle='--', label="Ideale NPCR (~99.6%)")
    plt.ylabel("Valore (%)")
    plt.xlabel("Indice Immagine di Test")
    plt.title("Sensibilità del Plaintext (NPCR)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/security_plaintext_npcr.png")
    plt.close()

    # 2. Grafico Comparativo Sensibilità Chiave vs Plaintext (Medie)
    plt.figure(figsize=(7, 4), dpi=120)
    labels = ['Plaintext Sensitivity', 'Key Sensitivity']
    npcr_means = [p_sens["npcr_mean"], k_sens["npcr_mean"]]
    uaci_means = [p_sens["uaci_mean"], k_sens["uaci_mean"]]
    
    x = np.arange(len(labels))
    width = 0.35
    plt.bar(x - width/2, npcr_means, width, label="NPCR Medio (%)", color="#2ca02c")
    plt.bar(x + width/2, uaci_means, width, label="UACI Medio (%)", color="#ff7f0e")
    plt.axhline(99.61, color='green', linestyle=':', alpha=0.7, label="Target NPCR 99.6%")
    plt.axhline(33.46, color='orange', linestyle=':', alpha=0.7, label="Target UACI 33.5%")
    plt.xticks(x, labels)
    plt.ylabel("Percentuale (%)")
    plt.title("Confronto Sensibilità (Plaintext vs Chiave)")
    plt.legend(loc='upper right', fontsize=8)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/security_sensitivity_comparison.png")
    plt.close()

    # 3. Istogramma Strict Avalanche Criterion (SAC) delle S-Box
    plt.figure(figsize=(10, 5), dpi=120)
    maps = list(sac_data.keys())
    vals = list(sac_data.values())
    bars = plt.bar(maps, vals, color="#9467bd")
    plt.axhline(0.50, color='r', linestyle='--', linewidth=2, label="Valore Ideale SAC (0.50 / 50%)")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Probabilità di Cambio Bit")
    plt.title("Strict Avalanche Criterion (SAC) per le S-Box delle 10 Mappe Caotiche")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    
    for bar in bars:
        height = bar.get_height()
        plt.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
                    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/security_sac_sbox.png")
    plt.close()
    print("Grafici salvati con successo nella cartella dei risultati.")

def main():
    print("=== AVVIO SCRIPT DI SICUREZZA CRITTOGRAFICA AVANZATA ===")
    
    p_sens = test_plaintext_sensitivity()
    k_sens = test_key_sensitivity()
    sac_data = test_sac_sbox()
    
    results = {
        "plaintext_sensitivity": p_sens,
        "key_sensitivity": k_sens,
        "sac_sbox": sac_data
    }
    
    output_file = os.path.join(OUTPUT_DIR, "security_tests_summary.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
        
    generate_security_charts(p_sens, k_sens, sac_data)
    print("\nTutti i test di sicurezza e la generazione delle immagini sono completati con successo!")

if __name__ == "__main__":
    main()
