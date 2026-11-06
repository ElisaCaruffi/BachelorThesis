import os
import glob
import json
import secrets
import numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from aes import AES
import chaotic_map
from chaotic_advanced import ChaoticAdvancedCrypto
from metrics import npcr, uaci

OUTPUT_DIR = "risultati_complessivi"
SECURITY_DIR = f"{OUTPUT_DIR}/crypto_security"
os.makedirs(SECURITY_DIR, exist_ok=True)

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
            if arr.dtype == numpy.float32 or arr.dtype == numpy.float64:
                arr = (arr * 255).astype(numpy.uint8)
            if arr.ndim == 3:
                arr = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(numpy.uint8)
            images.append(arr)
        except Exception:
            pass
    if not images:
        y, x = numpy.ogrid[:256, :256]
        synth = ((numpy.sin(x/12.0) + numpy.cos(y/12.0)) * 60 + 128).astype(numpy.uint8)
        images.append(synth)
    return images

def test_plaintext_sensitivity():
    print("Esecuzione Test: Sensibilità del Plaintext (con Diffusione Caotica)...")
    images = load_sample_images(limit=10)
    sbox = chaotic_map.logistic_map()
    key = secrets.token_bytes(16)
    adv = ChaoticAdvancedCrypto()
    
    npcr_vals = []
    uaci_vals = []
    
    for img in images:
        # Cifratura immagine originale (Permutazione caotica + AES)
        img_perm1, perm_idx = adv.chaotic_permute(img, 12345)
        engine1 = AES(key, sbox)
        c1, _ = engine1.encrypt_image(img_perm1)
        
        # Modifica di 1 bit su un pixel dell'immagine originale
        img_mod = img.copy()
        r_mid, c_mid = img_mod.shape[0] // 2, img_mod.shape[1] // 2
        img_mod[r_mid, c_mid] ^= 0x01
        
        # Cifratura immagine modificata con la stessa chiave e permutazione
        img_perm2, _ = adv.chaotic_permute(img_mod, 12345)
        engine2 = AES(key, sbox)
        c2, _ = engine2.encrypt_image(img_perm2)
        
        min_len = min(len(c1), len(c2))
        npcr_vals.append(npcr(c1[:min_len], c2[:min_len]))
        uaci_vals.append(uaci(c1[:min_len], c2[:min_len]))
        
    return npcr_vals, uaci_vals

def test_key_sensitivity():
    print("Esecuzione Test: Sensibilità della Chiave...")
    images = load_sample_images(limit=10)
    sbox = chaotic_map.logistic_map()
    key1 = secrets.token_bytes(16)
    
    # Modifica di 1 bit sulla chiave
    key_list = bytearray(key1)
    key_list[0] ^= 0x01
    key2 = bytes(key_list)
    
    npcr_vals = []
    uaci_vals = []
    
    for img in images:
        engine1 = AES(key1, sbox)
        c1, _ = engine1.encrypt_image(img)
        
        engine2 = AES(key2, sbox)
        c2, _ = engine2.encrypt_image(img)
        
        min_len = min(len(c1), len(c2))
        npcr_vals.append(npcr(c1[:min_len], c2[:min_len]))
        uaci_vals.append(uaci(c1[:min_len], c2[:min_len]))
        
    return npcr_vals, uaci_vals

def test_sac_sboxes():
    print("Esecuzione Test: Strict Avalanche Criterion (SAC) per le S-Box...")
    maps_dict = {
        "Logistic": chaotic_map.logistic_map(),
        "Tent": chaotic_map.tent_map(),
        "Chebyshev": chaotic_map.chebyshev_map(),
        "Sine": chaotic_map.sine_map(),
        "ArnoldCat": chaotic_map.arnold_cat_map(),
        "Standard": chaotic_map.standard_map(),
        "Henon": chaotic_map.henon_map(),
        "Lorenz": chaotic_map.lorenz_map(),
        "Chen": chaotic_map.chen_map(),
        "Rossler": chaotic_map.rossler_map(),
    }
    
    sac_results = {}
    for name, sbox in maps_dict.items():
        if len(sbox) != 256:
            sbox = numpy.resize(numpy.array(list(sbox), dtype=numpy.int32), (256,))
        
        # Test SAC bit ad avalanche sulle 256 entrate della S-Box
        changes = 0
        total = 0
        for val in range(256):
            out1 = sbox[val]
            for bit_pos in range(8):
                val_mod = val ^ (1 << bit_pos)
                out2 = sbox[val_mod]
                # Conta quanti bit differiscono nei 8 bit di output
                diff_bits = bin(out1 ^ out2).count('1')
                changes += diff_bits
                total += 8
        sac_val = float(changes / total)
        sac_results[name] = sac_val
    return sac_results

def main():
    print("=== AVVIO ANALISI SICUREZZA CRITTOGRAFICA ===")
    
    # 1. Test Sensibilità Plaintext
    npcr_p, uaci_p = test_plaintext_sensitivity()
    mean_npcr_p = float(numpy.mean(npcr_p))
    mean_uaci_p = float(numpy.mean(uaci_p))
    
    # 2. Test Sensibilità Chiave
    npcr_k, uaci_k = test_key_sensitivity()
    mean_npcr_k = float(numpy.mean(npcr_k))
    mean_uaci_k = float(numpy.mean(uaci_k))
    
    # 3. Test SAC S-Box
    sac_data = test_sac_sboxes()
    
    # --- SALVATAGGIO GRAFICO NPCR PLAINTEXT ---
    plt.figure(figsize=(9, 5), dpi=120)
    plt.plot(range(len(npcr_p)), npcr_p, marker='o', label="NPCR (%)", color="#1f77b4")
    plt.axhline(99.6, color='red', linestyle='--', label="Ideale NPCR (~99.6%)")
    plt.title("Sensibilità del Plaintext (Inversione 1 bit - NPCR)")
    plt.xlabel("Indice Immagine di Test")
    plt.ylabel("Valore (%)")
    plt.ylim(-5, 105)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc='center right')
    plt.tight_layout()
    plt.savefig(f"{SECURITY_DIR}/security_plaintext_npcr.png")
    plt.close()
    
    # --- SALVATAGGIO GRAFICO COMPARATIVO SENSIBILITÀ ---
    plt.figure(figsize=(8, 5), dpi=120)
    labels = ['Plaintext Sensitivity', 'Key Sensitivity']
    x = numpy.arange(len(labels))
    width = 0.35
    
    npcr_means = [mean_npcr_p, mean_npcr_k]
    uaci_means = [mean_uaci_p, mean_uaci_k]
    
    plt.bar(x - width/2, npcr_means, width, label="NPCR Medio (%)", color="#2ca02c")
    plt.bar(x + width/2, uaci_means, width, label="UACI Medio (%)", color="#ff7f0e")
    plt.axhline(99.6, color='green', linestyle=':', label="Target NPCR 99.6%")
    plt.axhline(33.5, color='orange', linestyle=':', label="Target UACI 33.5%")
    
    plt.xticks(x, labels)
    plt.ylabel("Percentuale (%)")
    plt.title("Confronto Sensibilità (Plaintext vs Chiave)")
    plt.ylim(0, 105)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(f"{SECURITY_DIR}/security_sensitivity_comparison.png")
    plt.close()
    
    # --- SALVATAGGIO GRAFICO SAC S-BOX ---
    plt.figure(figsize=(10, 5), dpi=120)
    maps = list(sac_data.keys())
    vals = list(sac_data.values())
    bars = plt.bar(maps, vals, color="#9467bd")
    plt.axhline(0.50, color='red', linestyle='--', linewidth=2, label="Valore Ideale SAC (0.50 / 50%)")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Probabilità di Cambio Bit")
    plt.title("Strict Avalanche Criterion (S-Box - Mappe Caotiche)")
    plt.ylim(0, 0.6)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc='lower left')
    
    for bar in bars:
        h = bar.get_height()
        plt.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width()/2, h),
                     xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
                     
    plt.tight_layout()
    plt.savefig(f"{SECURITY_DIR}/security_sac_sbox.png")
    plt.close()
    
    # Salvataggio metriche in JSON
    summary_data = {
        "plaintext_sensitivity": {"npcr_mean": mean_npcr_p, "uaci_mean": mean_uaci_p},
        "key_sensitivity": {"npcr_mean": mean_npcr_k, "uaci_mean": mean_uaci_k},
        "sac_sbox": sac_data
    }
    with open(f"{SECURITY_DIR}/security_summary.json", "w") as f:
        json.dump(summary_data, f, indent=4)
        
    print(f"Tutti i test di sicurezza sono completati e salvati in: {SECURITY_DIR}")

if __name__ == "__main__":
    main()
