import os
import glob
import numpy
import matplotlib.pyplot as plt
import secrets

from aes import AES
import chaotic_map
from attacks import salt_and_pepper, gaussian, speckle
import filters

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

# ssociazione attacco - dataset
ATTACK_CONFIGS = {
    "speckle": {
        "fn": lambda img: speckle(img, z=0.01, p=0.005),
        "path": "dataset/ssdd",
        "title": "Speckle (SSDD SAR)",
        "filters": {
            "Filtro di Lee": filters.lee_defense,
            "Media Mobile": filters.mean_defense,
            "Bilaterale": filters.bilateral_defense
        }
    },
    "gaussian": {
        "fn": lambda img: gaussian(img, mean=0.0, z=0.005, p=0.005),
        "path": "dataset/sentinel",
        "title": "Gaussiano (Sentinel-2)",
        "filters": {
            "Gaussiano": filters.gaussian_defense,
            "Media Mobile": filters.mean_defense,
            "Bilaterale": filters.bilateral_defense
        }
    },
    "salt_and_pepper": {
        "fn": lambda img: salt_and_pepper(img, density=0.005),
        "path": "dataset/sentinel",
        "title": "Salt & Pepper (Sentinel-2)",
        "filters": {
            "Mediano": filters.median_defense,
            "Bilaterale": filters.bilateral_defense
        }
    }
}

def get_plain_image(filepath: str) -> numpy.ndarray:
    img = plt.imread(filepath)
    if img.ndim == 3:
        img = 0.2989 * img[:, :, 0] + 0.5870 * img[:, :, 1] + 0.1140 * img[:, :, 2]
    if img.dtype != numpy.uint8:
        if img.max() <= 1.0:
            img = (img * 255.0).astype(numpy.uint8)
        else:
            img = numpy.clip(img, 0, 255).astype(numpy.uint8)
    return img

def get_first_image(base_path: str) -> str:
    exts = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.bmp", "*.JPG", "*.JPEG", "*.PNG")
    files = []
    for ext in exts:
        files.extend(glob.glob(f"{base_path}/**/{ext}", recursive=True))
    files = sorted(list(set(files)))
    if not files:
        raise FileNotFoundError(f"Nessuna immagine trovata in {base_path}")
    return files[0]

def main():
    os.makedirs("risultati", exist_ok=True)
    key = secrets.token_bytes(16)
    print(f"Key: {key.hex()}")
    # ------------------------------------------------------- scelgo attacco ------------------------------------------------------------
    attack_now = "salt_and_pepper"
    cfg = ATTACK_CONFIGS[attack_now]
    # prima immagine
    img_path = get_first_image(cfg["path"])
    img_orig = get_plain_image(img_path)
    print(f"Attacco: {cfg['title']}")
    print(f"Immagine test: {img_path} | Risoluzione: {img_orig.shape}")
    filter_names = list(cfg["filters"].keys())
    col_names = ["Originale", "Cifrata", f"Attaccata", "Decifrata"] + filter_names
    n_cols = len(col_names)
    n_rows = len(CHAOTIC_MAPS)
    # griglia
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 2.8 * n_rows), dpi=110)
    print("\nElaborazione delle 10 mappe caotiche")
    for row_idx, (m_name, fn_sbox) in enumerate(CHAOTIC_MAPS.items()):
        print(f" - Mappa: {m_name}")
        # aes con s-box
        engine = AES(master_key=key, custom_sbox=fn_sbox())
        # cifratura
        c_arr, orig_shape = engine.encrypt_image(img_orig)
        # attacco
        c_arr_2d = c_arr.reshape(-1, 16)
        c_att_2d = cfg["fn"](c_arr_2d)
        c_att = c_att_2d.flatten()
        # decifratura
        dec_raw = engine.decrypt_image(c_att, original_shape=orig_shape)
        # filtri specifici
        filtered_outputs = [filter_fn(dec_raw) for filter_fn in cfg["filters"].values()]
        cipher_disp = c_arr[:orig_shape[0] * orig_shape[1]].reshape(orig_shape)
        cipher_att_disp = c_att[:orig_shape[0] * orig_shape[1]].reshape(orig_shape)
        row_images = [img_orig, cipher_disp, cipher_att_disp, dec_raw] + filtered_outputs
        for col_idx, img_to_show in enumerate(row_images):
            ax = axes[row_idx, col_idx]
            ax.imshow(img_to_show, cmap="gray")
            ax.axis("off")
            # titoli
            if row_idx == 0:
                ax.set_title(col_names[col_idx], fontsize=11, fontweight="bold", pad=8)
        # nome mappa
        axes[row_idx, 0].text(-0.15, 0.5, m_name, transform=axes[row_idx, 0].transAxes, fontsize=11, fontweight="bold", va="center", ha="right", rotation=0)
    plt.tight_layout()
    out_file = os.path.join("risultati", f"confronto_mappe_{attack_now}.png")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()
    print(f"\nImmagine salvata in: {out_file}")

if __name__ == "__main__":
    main()
