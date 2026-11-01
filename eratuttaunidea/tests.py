import os
import glob
import numpy
import matplotlib.pyplot as plt
import secrets

from aes import AES
import chaotic_map
from attacks import salt_and_pepper, gaussian, speckle
from metrics import psnr, mse, npcr, uaci, entropy

CHAOTIC_MAPS = {
    "Logistic": chaotic_map.logistic_map,
    "Tent": chaotic_map.tent_map,
    "Chebyshev": chaotic_map.chebyshev_map,
    "ArnoldCat": chaotic_map.arnold_cat_map,
    "Lorenz": chaotic_map.lorenz_system,
    "Chen": chaotic_map.chen_system,
    "Standard": chaotic_map.standard_map,
    "Rossler": chaotic_map.rossler_system,
    "Henon": chaotic_map.henon_map,
    "Sine": chaotic_map.sine_map,
}

# associazione attacco-dataset
ATTACKS = {
    "speckle": {
        "fn": lambda img: speckle(img, z=0.01, p=0.005),
        "path": "dataset/ssdd",
        "desc": "Speckle (z=0.01, p=1.5%) [SSDD SAR]"
    },
    "salt_and_pepper": {
        "fn": lambda img: salt_and_pepper(img, density=0.005),
        "path": "dataset/sentinel",
        "desc": "Salt & Pepper (1.5%) [Sentinel-2]"
    },
    "gaussian": {
        "fn": lambda img: gaussian(img, mean=0.0, z=0.005, p=0.005),
        "path": "dataset/sentinel",
        "desc": "Gaussiano (z=0.005, p=1.5%) [Sentinel-2]"
    }
}

def get_plain_image(filepath: str) -> numpy.ndarray:
    # prende immagine e la converte in grayscale
    img = plt.imread(filepath)
    if img.ndim == 3:
        img = 0.2989 * img[:, :, 0] + 0.5870 * img[:, :, 1] + 0.1140 * img[:, :, 2]
    if img.dtype != numpy.uint8:
        if img.max() <= 1.0:
            img = (img * 255.0).astype(numpy.uint8)
        else:
            img = numpy.clip(img, 0, 255).astype(numpy.uint8)
    return img

def get_images(base_path: str, limit: int = None):
    # cerca immagini
    exts = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.bmp", "*.JPG", "*.JPEG", "*.PNG")
    files = []
    for ext in exts:
        files.extend(glob.glob(f"{base_path}/**/{ext}", recursive=True))
    files = sorted(list(set(files)))
    if limit is not None:
        return files[:limit]
    return files

def main():
    os.makedirs("risultati", exist_ok=True)
    session_key = secrets.token_bytes(16)
    print(f"Key: {session_key.hex()}")
    print("Inizializzazione delle S-Box")
    engines = {name: AES(master_key=session_key, custom_sbox=fn()) for name, fn in CHAOTIC_MAPS.items()}
    report_lines = [f"Session Key: {session_key.hex()}\n"]
    for atk_key, atk_cfg in ATTACKS.items():
        # Prende TUTTE le immagini disponibili
        files = get_images(atk_cfg["path"], limit=None)
        n_imgs = len(files)
        print(f"\nAttacco: {atk_cfg['desc']} ({n_imgs} immagini totali)")
        metrics_accum = {m: {"entropy": [], "psnr": [], "mse": [], "npcr": [], "uaci": []} for m in CHAOTIC_MAPS}
        step = max(1, n_imgs // 10)
        for idx, fpath in enumerate(files, 1):
            img = get_plain_image(fpath)
            for m_name, engine in engines.items():
                # cifratura
                c_arr, orig_shape = engine.encrypt_image(img)
                metrics_accum[m_name]["entropy"].append(entropy(c_arr))
                # adattamento a 2D per compatibilità con attacks.py
                c_arr_2d = c_arr.reshape(-1, 16)
                c_attacked_2d = atk_cfg["fn"](c_arr_2d)
                c_attacked = c_attacked_2d.flatten()
                # decifratura
                dec = engine.decrypt_image(c_attacked, original_shape=orig_shape)
                # calcolo metriche
                metrics_accum[m_name]["psnr"].append(psnr(img, dec))
                metrics_accum[m_name]["mse"].append(mse(img, dec))
                metrics_accum[m_name]["npcr"].append(npcr(img, dec))
                metrics_accum[m_name]["uaci"].append(uaci(img, dec))
            if idx % step == 0 or idx == n_imgs:
                print(f"{idx}/{n_imgs} immagini elaborate")
        # salvataggio tabella
        header = f"{'Mappa Caotica':<14} | {'Entropia':<9} | {'PSNR (dB)':<10} | {'MSE':<10} | {'NPCR (%)':<9} | {'UACI (%)':<9}"
        print(f"\nRisultati Medi - {atk_cfg['desc']}:")
        print(header)
        print("-" * len(header))
        report_lines.append(f"=== {atk_cfg['desc']} ===")
        report_lines.append(header)
        report_lines.append("-" * len(header))
        for m_name in CHAOTIC_MAPS:
            avg_ent = numpy.mean(metrics_accum[m_name]["entropy"])
            avg_psnr = numpy.mean(metrics_accum[m_name]["psnr"])
            avg_mse = numpy.mean(metrics_accum[m_name]["mse"])
            avg_npcr = numpy.mean(metrics_accum[m_name]["npcr"])
            avg_uaci = numpy.mean(metrics_accum[m_name]["uaci"])
            row = f"{m_name:<14} | {avg_ent:<9.4f} | {avg_psnr:<10.2f} | {avg_mse:<10.2f} | {avg_npcr:<9.4f} | {avg_uaci:<9.4f}"
            print(row)
            report_lines.append(row)
        report_lines.append("")
    out_txt = os.path.join("risultati", "confronto_mappe_attacchi.txt")
    with open(out_txt, "w") as f:
        f.write("\n".join(report_lines))
    print(f"\nTabella salvata in: {out_txt}")

if __name__ == "__main__":
    main()
