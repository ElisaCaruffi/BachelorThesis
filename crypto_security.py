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
        synth = ((numpy.sin(x / 12.0) + numpy.cos(y / 12.0)) * 60 + 128).astype(numpy.uint8)
        images.append(synth)
    return images


def test_plaintext_sensitivity():
    print("Running Test: Plaintext Sensitivity...")
    images = load_sample_images(limit=10)
    sbox = chaotic_map.logistic_map()
    key = secrets.token_bytes(16)
    fixed_iv = secrets.token_bytes(16)
    adv = ChaoticAdvancedCrypto()

    npcr_vals = []
    uaci_vals = []

    for img in images:
        img_perm1, _ = adv.chaotic_permute(img, 12345)
        engine1 = AES(key, sbox)
        c1, _ = engine1.encrypt_image(img_perm1, fixed_iv=fixed_iv)

        img_mod = img.copy()
        img_mod[0, 0] = 255 - img_mod[0, 0]
        r_mid, c_mid = img_mod.shape[0] // 2, img_mod.shape[1] // 2
        img_mod[r_mid, c_mid] = 255 - img_mod[r_mid, c_mid]

        img_perm2, _ = adv.chaotic_permute(img_mod, 12345)
        engine2 = AES(key, sbox)
        c2, _ = engine2.encrypt_image(img_perm2, fixed_iv=fixed_iv)

        min_len = min(len(c1), len(c2))
        arr1 = c1[:min_len]
        arr2 = c2[:min_len]

        npcr_val = float(numpy.sum(arr1 != arr2) / len(arr1) * 100.0)
        uaci_val = float(
            numpy.sum(numpy.abs(arr1.astype(numpy.float32) - arr2.astype(numpy.float32)))
            / (255.0 * len(arr1))
            * 100.0
        )

        npcr_vals.append(npcr_val)
        uaci_vals.append(uaci_val)

    return npcr_vals, uaci_vals


def test_key_sensitivity():
    print("Running Test: Key Sensitivity...")
    images = load_sample_images(limit=10)
    sbox = chaotic_map.logistic_map()
    key1 = secrets.token_bytes(16)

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
    print("Running Test: Strict Avalanche Criterion (SAC) for S-Boxes...")
    maps_dict = {
        "Logistic": chaotic_map.logistic_map(),
        "Tent": chaotic_map.tent_map(),
        "Chebyshev": chaotic_map.chebyshev_map(),
        "Sine": chaotic_map.sine_map(),
        "ArnoldCat": chaotic_map.arnold_cat_map(),
        "Standard": chaotic_map.standard_map(),
        "Henon": chaotic_map.henon_map(),
        "Lorenz": chaotic_map.lorenz_system(),
        "Chen": chaotic_map.chen_system(),
        "Rossler": chaotic_map.rossler_system(),
    }

    sac_results = {}
    for name, sbox in maps_dict.items():
        if len(sbox) != 256:
            sbox = numpy.resize(numpy.array(list(sbox), dtype=numpy.int32), (256,))

        changes = 0
        total = 0
        for val in range(256):
            out1 = sbox[val]
            for bit_pos in range(8):
                val_mod = val ^ (1 << bit_pos)
                out2 = sbox[val_mod]
                diff_bits = bin(out1 ^ out2).count('1')
                changes += diff_bits
                total += 8
        sac_val = float(changes / total)
        sac_results[name] = sac_val
    return sac_results


def calculate_shannon_entropy(img_array: numpy.ndarray) -> float:
    flattened = img_array.flatten()
    histogram, _ = numpy.histogram(flattened, bins=256, range=(0, 256), density=True)
    histogram = histogram[histogram > 0]
    entropy = -numpy.sum(histogram * numpy.log2(histogram))
    return float(entropy)


def test_entropy():
    print("Running Test: Shannon Entropy...")
    images = load_sample_images(limit=5)
    sample_img = images[0] if images else numpy.random.randint(0, 256, (256, 256), dtype=numpy.uint8)
    pt_entropy = calculate_shannon_entropy(sample_img)

    maps_dict = {
        "Logistic": chaotic_map.logistic_map(),
        "Tent": chaotic_map.tent_map(),
        "Chebyshev": chaotic_map.chebyshev_map(),
        "Sine": chaotic_map.sine_map(),
        "ArnoldCat": chaotic_map.arnold_cat_map(),
        "Standard": chaotic_map.standard_map(),
        "Henon": chaotic_map.henon_map(),
        "Lorenz": chaotic_map.lorenz_system(),
        "Chen": chaotic_map.chen_system(),
        "Rossler": chaotic_map.rossler_system(),
    }

    key = secrets.token_bytes(16)
    entropy_results = {}

    for name, sbox in maps_dict.items():
        engine = AES(key, custom_sbox=sbox)
        ciphertext, _ = engine.encrypt_image(sample_img)
        ct_entropy = calculate_shannon_entropy(ciphertext)
        entropy_results[name] = {"plaintext": pt_entropy, "ciphertext": ct_entropy}

    return entropy_results


def annotate_bars(bars, fmt="{:.2f}", fontsize=8):
    for bar in bars:
        h = bar.get_height()
        plt.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


def main():
    print("=== STARTING CRYPTOGRAPHIC SECURITY ANALYSIS ===")

    npcr_p, uaci_p = test_plaintext_sensitivity()
    mean_npcr_p = float(numpy.mean(npcr_p))
    mean_uaci_p = float(numpy.mean(uaci_p))

    npcr_k, uaci_k = test_key_sensitivity()
    mean_npcr_k = float(numpy.mean(npcr_k))
    mean_uaci_k = float(numpy.mean(uaci_k))

    sac_data = test_sac_sboxes()
    entropy_data = test_entropy()

    # 1. Sensitivity Comparison (distinct ideal reference lines for NPCR and UACI)
    plt.figure(figsize=(8.5, 5.2), dpi=120)
    labels = ["Plaintext Sensitivity", "Key Sensitivity"]
    x = numpy.arange(len(labels))
    width = 0.34
    npcr_means = [mean_npcr_p, mean_npcr_k]
    uaci_means = [mean_uaci_p, mean_uaci_k]

    bars_npcr = plt.bar(x - width / 2, npcr_means, width, label="Mean NPCR (%)", color="#2ca02c")
    bars_uaci = plt.bar(x + width / 2, uaci_means, width, label="Mean UACI (%)", color="#ff7f0e")

    npcr_ideal = 255.0 / 256.0 * 100.0
    uaci_ideal = 257.0 / (3.0 * 256.0) * 100.0

    plt.axhline(npcr_ideal, color="#1b7837", linestyle="--", linewidth=1.4, label=f"Ideal NPCR ({npcr_ideal:.2f}%)")
    plt.axhline(uaci_ideal, color="#b35806", linestyle="-.", linewidth=1.4, label=f"Ideal UACI ({uaci_ideal:.2f}%)")

    plt.xticks(x, labels)
    plt.xlabel("Sensitivity Test Scenario")
    plt.ylabel("Percentage (%)")
    plt.title("Sensitivity Comparison: Plaintext vs Key")
    plt.ylim(0, 112)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="upper right", fontsize=8.5)
    annotate_bars(bars_npcr, fmt="{:.2f}%", fontsize=8)
    annotate_bars(bars_uaci, fmt="{:.2f}%", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{SECURITY_DIR}/security_sensitivity_comparison.png")
    plt.close()

    # 2. SAC on Chaotic S-Boxes
    plt.figure(figsize=(10.5, 5.2), dpi=120)
    maps = list(sac_data.keys())
    vals = list(sac_data.values())
    bars_sac = plt.bar(maps, vals, color="#9467bd")
    plt.axhline(0.50, color="#d62728", linestyle="--", linewidth=1.8, label="Ideal SAC (0.50 bit/bit)")
    plt.xticks(rotation=30, ha="right")
    plt.xlabel("Chaotic Map S-Box")
    plt.ylabel("Bit Change Probability (ratio)")
    plt.title("Strict Avalanche Criterion Across Chaotic S-Boxes")
    plt.ylim(0, 0.62)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower left", fontsize=8.5)
    annotate_bars(bars_sac, fmt="{:.3f}", fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{SECURITY_DIR}/security_sac_sbox.png")
    plt.close()

    # 3. Shannon Entropy Comparison
    plt.figure(figsize=(11, 5.2), dpi=120)
    entropy_maps = list(entropy_data.keys())
    pt_vals = [entropy_data[m]["plaintext"] for m in entropy_maps]
    ct_vals = [entropy_data[m]["ciphertext"] for m in entropy_maps]
    x_ent = numpy.arange(len(entropy_maps))

    bars_pt = plt.bar(x_ent - width / 2, pt_vals, width, label="Plaintext (bits/pixel)", color="#1f77b4")
    bars_ct = plt.bar(x_ent + width / 2, ct_vals, width, label="Ciphertext (bits/pixel)", color="#2ca02c")
    plt.axhline(8.0, color="#d62728", linestyle="--", linewidth=1.5, label="Theoretical Maximum (8.00 bits/pixel)")
    plt.xticks(x_ent, entropy_maps, rotation=30, ha="right")
    plt.xlabel("Chaotic Map S-Box")
    plt.ylabel("Shannon Entropy (bits/pixel)")
    plt.title("Shannon Entropy Comparison: Plaintext vs Ciphertext")
    plt.ylim(0, 9.2)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", fontsize=8.5)
    annotate_bars(bars_pt, fmt="{:.2f}", fontsize=7.5)
    annotate_bars(bars_ct, fmt="{:.3f}", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(f"{SECURITY_DIR}/security_entropy_comparison.png")
    plt.close()

    summary_data = {
        "plaintext_sensitivity": {"npcr_mean": mean_npcr_p, "uaci_mean": mean_uaci_p},
        "key_sensitivity": {"npcr_mean": mean_npcr_k, "uaci_mean": mean_uaci_k},
        "sac_sbox": sac_data,
        "entropy": entropy_data,
    }
    with open(f"{SECURITY_DIR}/security_summary.json", "w") as f:
        json.dump(summary_data, f, indent=4)

    print(f"Security evaluation plots and summary saved in: {SECURITY_DIR}")


if __name__ == "__main__":
    main()