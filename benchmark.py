import os
import glob
import json
import secrets
import gc
import numpy as np

import matplotlib
matplotlib.use('Agg')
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

MAX_IMAGES_PER_DATASET = 1000

def apply_speckle(arr):
    return speckle(arr, 0.01, 0.003)

def apply_gaussian(arr):
    return gaussian(arr, 0.0, 0.003, 0.003)

def apply_salt_and_pepper(arr):
    return salt_and_pepper(arr, 0.003)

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
        "filter": filters.lee_defense
    },
    "gaussian": {
        "fn": apply_gaussian,
        "path": "dataset/sentinel/River/River",
        "name": "Gaussiano (Sentinel-2 River)",
        "filter": filters.bilateral_defense
    },
    "salt_and_pepper": {
        "fn": apply_salt_and_pepper,
        "path": "dataset/sentinel/River/River",
        "name": "Salt & Pepper (Sentinel-2 River)",
        "filter": filters.median_defense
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
        except Exception:
            pass
    return images

def save_pipeline_grid(rows_data, output_file, pipeline_name, attack_name):
    fig, axes = plt.subplots(10, 5, figsize=(14, 22), dpi=90)
    fig.suptitle(f"{pipeline_name} - {attack_name}", fontsize=12, y=0.995)

    map_names = list(rows_data.keys())
    for r_idx, m_name in enumerate(map_names):
        cols = rows_data[m_name]
        for c_idx, (col_title, img_arr) in enumerate(cols):
            ax = axes[r_idx, c_idx]
            ax.imshow(img_arr, cmap="gray", vmin=0, vmax=255)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=9, pad=4)
            if c_idx == 0:
                ax.set_ylabel(m_name, fontsize=10, fontweight="bold", labelpad=6)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches="tight")
    plt.close('all')
    gc.collect()

def main():
    loaded_datasets = {}
    for attack_key, att_cfg in ATTACK_CONFIGS.items():
        ds = load_dataset_exact(att_cfg["path"], MAX_IMAGES_PER_DATASET)
        if not ds:
            y, x = np.ogrid[:256, :256]
            synth = ((np.sin(x/12.0) + np.cos(y/12.0)) * 60 + 128).astype(np.uint8)
            ds = [("synthetic_test.png", synth)]
        loaded_datasets[attack_key] = ds

    all_results = {"pipeline_1_fec": {}, "pipeline_2_aead": {}}
    for attack_key in ATTACK_CONFIGS:
        all_results["pipeline_1_fec"][attack_key] = {}
        all_results["pipeline_2_aead"][attack_key] = {}

    wm = DualWatermark(10.0)
    adv = ChaoticAdvancedCrypto()
    fec = NativeSatFEC(32)
    payload_bits = np.ones(64, dtype=np.uint8)

    total_tasks = len(ATTACK_CONFIGS) * len(MAPS)
    completed_tasks = 0

    for attack_key, att_cfg in ATTACK_CONFIGS.items():
        dataset = loaded_datasets[attack_key]
        p1_visual_rows = {}
        p2_visual_rows = {}

        for map_name, (map_fn, category) in MAPS.items():
            completed_tasks += 1
            print(f"Task {completed_tasks:02d}/{total_tasks}: {att_cfg['name']} - {map_name}")

            sbox = map_fn()
            m1_list = []
            m2_list = []

            for idx, (filename, img) in enumerate(dataset):
                if idx > 0 and idx % 100 == 0:
                    print(f"  {idx}/{len(dataset)} immagini elaborate...")

                is_test_img = (idx == 0)

                img_wm = wm.embed_dual(img, payload_bits)
                img_scrambled, perm_idx = adv.chaotic_permute(img_wm, 12345)

                key = secrets.token_bytes(16)
                engine = AES(key, sbox)
                c_arr, orig_shape = engine.encrypt_image(img_scrambled)
                c_bytes = c_arr.tobytes()

                tx_fec = fec.encode(c_bytes)
                tx_stream, orig_len, pad_len = fec.interleave(tx_fec)
                tx_mat = np.frombuffer(tx_stream, dtype=np.uint8).reshape(-1, 16)
                rx_mat_p1 = att_cfg["fn"](tx_mat)
                rx_stream = rx_mat_p1.flatten().tobytes()
                rx_deinterleaved = fec.deinterleave(rx_stream, orig_len, pad_len)
                recovered_c_bytes = fec.decode(rx_deinterleaved)[:len(c_bytes)]

                errors_rem = np.count_nonzero(
                    np.frombuffer(c_bytes, dtype=np.uint8) != np.frombuffer(recovered_c_bytes, dtype=np.uint8)
                )
                c_rec_arr = np.frombuffer(recovered_c_bytes, dtype=np.uint8)
                dec_scrambled_p1 = engine.decrypt_image(c_rec_arr, orig_shape)
                dec_raw_p1 = adv.chaotic_inverse_permute(dec_scrambled_p1, perm_idx)

                if errors_rem > 0:
                    final_p1 = att_cfg["filter"](dec_raw_p1)
                else:
                    final_p1 = dec_raw_p1.copy()

                ext_bits_p1 = wm.extract_robust(final_p1, img, 64)
                ber_p1 = float(np.count_nonzero(payload_bits != ext_bits_p1) / 64.0 * 100.0)

                m1_list.append({
                    "entropy": entropy(c_arr),
                    "psnr": psnr(img, final_p1),
                    "mse": mse(img, final_p1),
                    "npcr": npcr(img, final_p1),
                    "uaci": uaci(img, final_p1),
                    "ber": ber_p1
                })

                aead = TiledAEAD(key, sbox, 16)
                tiles, full_shape = aead.encrypt_and_tag(img_scrambled)
                c_concat = np.frombuffer(b"".join([t["cipher_bytes"] for t in tiles]), dtype=np.uint8)

                attacked_tiles = []
                for t in tiles:
                    c_tile_arr = np.frombuffer(t["cipher_bytes"], dtype=np.uint8).reshape(-1, 16)
                    c_att = att_cfg["fn"](c_tile_arr).flatten().tobytes()
                    attacked_tiles.append({
                        "r_start": t["r_start"], "r_end": t["r_end"],
                        "c_start": t["c_start"], "c_end": t["c_end"],
                        "shape": t["shape"],
                        "cipher_bytes": c_att, "tag": t["tag"]
                    })

                raw_decrypted, missing_mask, stats = aead.verify_and_decrypt(attacked_tiles, full_shape)
                inpainted = filters.inpaint_tiles_defense(raw_decrypted, missing_mask, 16)
                final_p2 = adv.chaotic_inverse_permute(inpainted, perm_idx)

                ext_bits_p2 = wm.extract_robust(final_p2, img, 64)
                ber_p2 = float(np.count_nonzero(payload_bits != ext_bits_p2) / 64.0 * 100.0)

                m2_list.append({
                    "entropy": entropy(c_concat),
                    "psnr": psnr(img, final_p2),
                    "mse": mse(img, final_p2),
                    "npcr": npcr(img, final_p2),
                    "uaci": uaci(img, final_p2),
                    "ber": ber_p2,
                    "integrity_ratio": stats["integrity_ratio"]
                })

                if is_test_img:
                    c_vis = c_arr[:img.size].reshape(img.shape).copy()
                    rx_p1_vis = rx_mat_p1.flatten()[:img.size].reshape(img.shape).copy()
                    
                    att_bytes = b"".join([at["cipher_bytes"] for at in attacked_tiles])
                    rx_p2_vis = np.frombuffer(att_bytes, dtype=np.uint8)[:img.size].reshape(img.shape).copy()

                    p1_visual_rows[map_name] = [
                        ("Plain", img.copy()),
                        ("Watermark+Scramble", img_scrambled.copy()),
                        ("Cifrata", c_vis),
                        ("Attaccata (Canale)", rx_p1_vis),
                        ("Decifrata", final_p1.copy())
                    ]

                    p2_visual_rows[map_name] = [
                        ("Plain", img.copy()),
                        ("Watermark+Scramble", img_scrambled.copy()),
                        ("Cifrata", c_vis),
                        ("Attaccata (Canale)", rx_p2_vis),
                        ("Decifrata", final_p2.copy())
                    ]

            def mean_metric(lst):
                keys = ["entropy", "psnr", "mse", "npcr", "uaci", "ber"]
                return {k: float(np.mean([item[k] for item in lst])) for k in keys}

            p1_avg = mean_metric(m1_list)
            p1_avg["category"] = category
            p2_avg = mean_metric(m2_list)
            p2_avg["category"] = category
            p2_avg["integrity_ratio"] = float(np.mean([item["integrity_ratio"] for item in m2_list]))

            all_results["pipeline_1_fec"][attack_key][map_name] = p1_avg
            all_results["pipeline_2_aead"][attack_key][map_name] = p2_avg
            gc.collect()

        save_pipeline_grid(p1_visual_rows, f"{SUMMARY_IMG_DIR}/p1_{attack_key}_summary_10x5.png", "Pipeline 1 (FEC)", att_cfg["name"])
        save_pipeline_grid(p2_visual_rows, f"{SUMMARY_IMG_DIR}/p2_{attack_key}_summary_10x5.png", "Pipeline 2 (AEAD)", att_cfg["name"])

    with open(f"{OUTPUT_DIR}/benchmark_summary.json", "w") as f:
        json.dump(all_results, f, indent=4)

if __name__ == "__main__":
    main()
