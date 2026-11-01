import os
import glob
import json
import secrets
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from aes import AES
import chaotic_map
from attacks import speckle, salt_and_pepper, gaussian
from metrics import entropy, psnr, mse, npcr, uaci
import filters
from fec_channel import NativeSatFEC
from aead import TiledAEAD
from watermark import DualWatermark
from chaotic_advanced import ChaoticAdvancedCrypto

OUTPUT_DIR = "risultati_benchmark"
SUMMARY_IMG_DIR = f"{OUTPUT_DIR}/visual_summary"
os.makedirs(SUMMARY_IMG_DIR, exist_ok=True)

MAX_IMAGES_PER_DATASET = 200

# ---------------------------------------------------------------------------
# FUNZIONI ATTACCHI E FILTRI
# ---------------------------------------------------------------------------
def apply_speckle(arr):
    return speckle(arr, z=0.01, p=0.005)

def apply_gaussian(arr):
    return gaussian(arr, mean=0.0, z=0.005, p=0.005)

def apply_salt_and_pepper(arr):
    return salt_and_pepper(arr, density=0.005)

def filter_lee(img):
    return filters.lee_defense(img)

def filter_bilateral(img):
    return filters.bilateral_defense(img)

def filter_median(img):
    return filters.median_defense(img, k=3)

MAPS = {
    "Logistic": (chaotic_map.logistic_map, "1D"),
    "Tent": (chaotic_map.tent_map, "1D"),
    "Chebyshev": (chaotic_map.chebyshev_map, "1D"),
    "Sine": (chaotic_map.sine_map, "1D"),
    "ArnoldCat": (chaotic_map.arnold_cat_map, "2D"),
    "Standard": (chaotic_map.standard_map, "2D"),
    "Henon": (chaotic_map.henon_map, "2D"),
    "Lorenz": (chaotic_map.lorenz_system, "3D"),
    "Chen": (chaotic_map.chen_system, "3D"),
    "Rossler": (chaotic_map.rossler_system, "3D")
}

ATTACK_CONFIGS = {
    "speckle": {
        "fn": apply_speckle,
        "path": "dataset/ssdd/JPEGImages_ssdd/JPEGImages_ssdd",
        "name": "Speckle (SAR SSDD)",
        "filter": filter_lee
    },
    "gaussian": {
        "fn": apply_gaussian,
        "path": "dataset/sentinel/River/River",
        "name": "Gaussiano (Sentinel-2 River)",
        "filter": filter_bilateral
    },
    "salt_and_pepper": {
        "fn": apply_salt_and_pepper,
        "path": "dataset/sentinel/River/River",
        "name": "Salt & Pepper (Sentinel-2 River)",
        "filter": filter_median
    }
}

def load_dataset_exact(folder_path, limit=MAX_IMAGES_PER_DATASET):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.bmp")
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(folder_path, ext)))
    images = []
    for f in sorted(files)[:limit]:
        try:
            arr = mpimg.imread(f)
            if arr.dtype == np.float32 or arr.dtype == np.float64:
                arr = (arr * 255).astype(np.uint8)
            if arr.ndim == 3:
                arr = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)
            images.append((os.path.basename(f), arr))
        except Exception as e:
            print(f"[Warning] Impossibile leggere {f}: {e}")
    return images

# ---------------------------------------------------------------------------
# PIPELINE 1 (FEC + INTERLEAVING)
# ---------------------------------------------------------------------------
def run_pipeline_1_fec(img, sbox, attack_fn, defense_filter, collect_visual=False):
    wm = DualWatermark(alpha=10.0)
    adv = ChaoticAdvancedCrypto()
    fec = NativeSatFEC(interleave_depth=32)
    
    payload_bits = np.ones(64, dtype=np.uint8)
    img_wm = wm.embed_dual(img, payload_bits)
    
    img_scrambled, perm_idx = adv.chaotic_permute(img_wm, seed=12345)
    
    key = secrets.token_bytes(16)
    engine = AES(master_key=key, custom_sbox=sbox)
    c_arr, orig_shape = engine.encrypt_image(img_scrambled)
    c_bytes = c_arr.tobytes()
    
    tx_fec = fec.encode(c_bytes)
    tx_stream, orig_len, pad_len = fec.interleave(tx_fec)
    
    tx_mat = np.frombuffer(tx_stream, dtype=np.uint8).reshape(-1, 16)
    rx_mat = attack_fn(tx_mat)
    rx_stream = rx_mat.flatten().tobytes()
    
    rx_deinterleaved = fec.deinterleave(rx_stream, orig_len, pad_len)
    recovered_c_bytes = fec.decode(rx_deinterleaved)[:len(c_bytes)]
    
    errors_remaining = np.count_nonzero(
        np.frombuffer(c_bytes, dtype=np.uint8) != np.frombuffer(recovered_c_bytes, dtype=np.uint8)
    )
    
    c_recovered_arr = np.frombuffer(recovered_c_bytes, dtype=np.uint8)
    dec_scrambled = engine.decrypt_image(c_recovered_arr, original_shape=orig_shape)
    dec_raw = adv.chaotic_inverse_permute(dec_scrambled, perm_idx)
    
    if errors_remaining > 0:
        final_img = defense_filter(dec_raw)
        filter_triggered = True
    else:
        final_img = dec_raw.copy()
        filter_triggered = False
        
    extracted_bits = wm.extract_robust(final_img, img, n_bits=64)
    ber = (np.count_nonzero(payload_bits != extracted_bits) / 64.0) * 100.0
    tamper_mask = wm.detect_fragile(final_img)
    
    vis_data = None
    if collect_visual:
        c_vis = c_arr[:img.size].reshape(img.shape)
        rx_vis = rx_mat.flatten()[:img.size].reshape(img.shape)
        vis_data = [
            ("Originale", img, "gray"),
            ("Watermarked", img_wm, "gray"),
            ("Cifrata", c_vis, "gray"),
            ("Canale Fisico", rx_vis, "gray"),
            (f"Ricostruita (Filtro: {filter_triggered})", final_img, "gray"),
            (f"Tamper (BER: {ber:.1f}%)", tamper_mask, "gray")
        ]

    metrics = {
        "entropy": entropy(c_arr),
        "psnr": psnr(img, final_img),
        "mse": mse(img, final_img),
        "npcr": npcr(img, final_img),
        "uaci": uaci(img, final_img),
        "ber": ber,
        "filter_triggered": filter_triggered
    }
    return metrics, vis_data

# ---------------------------------------------------------------------------
# PIPELINE 2 (TILED AEAD)
# ---------------------------------------------------------------------------
def run_pipeline_2_aead(img, sbox, attack_fn, collect_visual=False):
    wm = DualWatermark(alpha=10.0)
    adv = ChaoticAdvancedCrypto()
    
    payload_bits = np.ones(64, dtype=np.uint8)
    img_wm = wm.embed_dual(img, payload_bits)
    
    img_scrambled, perm_idx = adv.chaotic_permute(img_wm, seed=12345)
    
    key = secrets.token_bytes(16)
    aead = TiledAEAD(master_key=key, sbox=sbox, tile_size=32)
    tiles, full_shape = aead.encrypt_and_tag(img_scrambled)
    
    c_concat = np.frombuffer(b"".join([t["cipher_bytes"] for t in tiles]), dtype=np.uint8)
    c_entropy = entropy(c_concat)
    
    attacked_tiles = []
    for t in tiles:
        c_tile_arr = np.frombuffer(t["cipher_bytes"], dtype=np.uint8).reshape(-1, 16)
        c_att = attack_fn(c_tile_arr).flatten().tobytes()
        attacked_tiles.append({
            "r_start": t["r_start"], "r_end": t["r_end"],
            "c_start": t["c_start"], "c_end": t["c_end"],
            "shape": t["shape"],
            "cipher_bytes": c_att, "tag": t["tag"]
        })
        
    raw_decrypted, missing_mask, stats = aead.verify_and_decrypt(attacked_tiles, full_shape)
    inpainted = filters.inpaint_tiles_defense(raw_decrypted, missing_mask, tile_size=32)
    final_img = adv.chaotic_inverse_permute(inpainted, perm_idx)
    
    extracted_bits = wm.extract_robust(final_img, img, n_bits=64)
    ber = (np.count_nonzero(payload_bits != extracted_bits) / 64.0) * 100.0
    tamper_mask = wm.detect_fragile(final_img)

    vis_data = None
    if collect_visual:
        c_vis = c_concat[:img.size].reshape(img.shape)
        vis_data = [
            ("Originale", img, "gray"),
            ("Watermarked", img_wm, "gray"),
            ("Cifrata Concatenata", c_vis, "gray"),
            (f"Scarti AEAD ({stats['integrity_ratio']:.1f}% OK)", (missing_mask * 255).astype(np.uint8), "gray"),
            ("Post-Inpainting", final_img, "gray"),
            (f"Tamper (BER: {ber:.1f}%)", tamper_mask, "gray")
        ]

    metrics = {
        "entropy": c_entropy,
        "psnr": psnr(img, final_img),
        "mse": mse(img, final_img),
        "npcr": npcr(img, final_img),
        "uaci": uaci(img, final_img),
        "ber": ber,
        "integrity_ratio": stats["integrity_ratio"],
        "discarded_tiles": stats["discarded_tiles"]
    }
    return metrics, vis_data

# ---------------------------------------------------------------------------
# SALVATAGGIO PANNELLO COMPOSITO 10x6
# ---------------------------------------------------------------------------
def save_summary_grid_10x6(rows_data, output_file, pipeline_name, attack_name):
    """
    Genera una singola figura con 10 righe (le mappe caotiche) e 6 colonne (gli stadi della pipeline).
    """
    fig, axes = plt.subplots(10, 6, figsize=(18, 28), dpi=100)
    fig.suptitle(f"{pipeline_name} - Attacco: {attack_name}\nConfronto sulle 10 Mappe Caotiche (Immagine nativa di test)", fontsize=15, y=0.995)

    map_names = list(rows_data.keys())
    for r_idx, m_name in enumerate(map_names):
        cols = rows_data[m_name]
        for c_idx, (col_title, img_arr, cmap_name) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.imshow(img_arr, cmap=cmap_name, vmin=0, vmax=255)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=10, pad=6)
            if c_idx == 0:
                ax.set_ylabel(m_name, fontsize=11, fontweight="bold", labelpad=8)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("=" * 80)
    print(f"BENCHMARK COMPATTO (PRIME {MAX_IMAGES_PER_DATASET} IMMAGINI)")
    print("ZERO RESIZE, ZERO CROP, ZERO PADDING, ZERO CV2")
    print("=" * 80)
    
    loaded_datasets = {}
    for attack_key, att_cfg in ATTACK_CONFIGS.items():
        print(f"Caricamento {att_cfg['name']} da: {att_cfg['path']} ...")
        ds = load_dataset_exact(att_cfg["path"], limit=MAX_IMAGES_PER_DATASET)
        if not ds:
            print(f"[ATTENZIONE] Nessuna immagine in {att_cfg['path']}. Genero immagine sintetica.")
            y, x = np.ogrid[:256, :256]
            synth = ((np.sin(x/12.0) + np.cos(y/12.0)) * 60 + 128).astype(np.uint8)
            ds = [("synthetic_test.png", synth)]
        else:
            print(f" -> Caricate {len(ds)} immagini native.")
        loaded_datasets[attack_key] = ds

    all_results = {"pipeline_1_fec": {}, "pipeline_2_aead": {}}
    for attack_key in ATTACK_CONFIGS:
        all_results["pipeline_1_fec"][attack_key] = {}
        all_results["pipeline_2_aead"][attack_key] = {}

    total_tasks = len(ATTACK_CONFIGS) * len(MAPS)
    completed_count = 0

    for attack_key, att_cfg in ATTACK_CONFIGS.items():
        dataset = loaded_datasets[attack_key]
        print(f"\n>>> ATTACCO: {att_cfg['name']} ({len(dataset)} immagini)")

        p1_summary_rows = {}
        p2_summary_rows = {}

        for map_name, (map_fn, category) in MAPS.items():
            completed_count += 1
            print(f"[{completed_count:02d}/{total_tasks}] Mappa: {map_name:<10} ({category})... ", end="", flush=True)

            sbox = map_fn()
            m1_list = []
            m2_list = []

            for idx, (filename, img) in enumerate(dataset):
                if idx > 0 and idx % 50 == 0:
                    print(f"{idx}..", end="", flush=True)

                is_test_img = (idx == 0)
                m1, vis_p1 = run_pipeline_1_fec(img, sbox, att_cfg["fn"], att_cfg["filter"], collect_visual=is_test_img)
                m2, vis_p2 = run_pipeline_2_aead(img, sbox, att_cfg["fn"], collect_visual=is_test_img)

                if is_test_img:
                    p1_summary_rows[map_name] = vis_p1
                    p2_summary_rows[map_name] = vis_p2

                m1_list.append(m1)
                m2_list.append(m2)

            def mean_dict(d_list):
                keys = ["entropy", "psnr", "mse", "npcr", "uaci", "ber"]
                return {k: float(np.mean([item[k] for item in d_list])) for k in keys}

            p1_avg = mean_dict(m1_list)
            p1_avg["category"] = category
            p2_avg = mean_dict(m2_list)
            p2_avg["category"] = category
            p2_avg["integrity_ratio"] = float(np.mean([item["integrity_ratio"] for item in m2_list]))

            all_results["pipeline_1_fec"][attack_key][map_name] = p1_avg
            all_results["pipeline_2_aead"][attack_key][map_name] = p2_avg

            print(f" [OK] (P1 PSNR: {p1_avg['psnr']:.1f} dB | P2 PSNR: {p2_avg['psnr']:.1f} dB)")

        # Genera i 2 pannelli 10x6 per l'attacco corrente (1 per P1, 1 per P2)
        p1_out_img = f"{SUMMARY_IMG_DIR}/p1_{attack_key}_summary_10x6.png"
        p2_out_img = f"{SUMMARY_IMG_DIR}/p2_{attack_key}_summary_10x6.png"
        
        save_summary_grid_10x6(p1_summary_rows, p1_out_img, "Pipeline 1 (FEC + Interleaving)", att_cfg["name"])
        save_summary_grid_10x6(p2_summary_rows, p2_out_img, "Pipeline 2 (Tiled AEAD + Inpainting)", att_cfg["name"])
        print(f" -> Salvati pannelli comparativi 10x6 per {attack_key} in {SUMMARY_IMG_DIR}/")

    # Salvataggio dati quantitativi finali per graphics.py
    with open(f"{OUTPUT_DIR}/benchmark_summary.json", "w") as f:
        json.dump(all_results, f, indent=4)
        
    print("\n" + "=" * 80)
    print(f"BENCHMARK COMPLETATO CON SUCCESSO!")
    print(f"Riepilogo metriche: {OUTPUT_DIR}/benchmark_summary.json")
    print(f"6 Pannelli comparativi 10x6 salvati in: {SUMMARY_IMG_DIR}/")
    print("Ora puoi eseguire: python graphics.py")
    print("=" * 80)

if __name__ == "__main__":
    main()
