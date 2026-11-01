import numpy as np
import matplotlib.pyplot as plt
import secrets

from aes import AES
import chaotic_map
from metrics import psnr
import filters
from watermark import DualWatermark

def main():
    print("=== TEST COMPLETO DUAL WATERMARKING (ROBUSTO + FRAGILE) ===")
    wm = DualWatermark(alpha=12.0)
    y, x = np.ogrid[:256, :256]
    img_orig = ((np.sin(x / 10.0) + np.cos(y / 10.0)) * 60 + 128).astype(np.uint8)
    np.random.seed(42)
    payload_bits = np.random.randint(0, 2, 64, dtype=np.uint8)
    img_watermarked = wm.embed_dual(img_orig, payload_bits)
    print(f"Qualità post-embedding duale: PSNR = {psnr(img_orig, img_watermarked):.2f} dB")
    session_key = secrets.token_bytes(16)
    sbox = chaotic_map.arnold_cat_map()
    cipher_engine = AES(master_key=session_key, custom_sbox=sbox)
    c_arr, orig_shape = cipher_engine.encrypt_image(img_watermarked)
    dec_img = cipher_engine.decrypt_image(c_arr, original_shape=orig_shape)
    tampered_img = dec_img.copy()
    tampered_img[80:130, 90:150] = 250  # falso target inserito
    tamper_mask = wm.detect_fragile(tampered_img)
    tampered_detected = np.count_nonzero(tamper_mask == 255)
    print(f"\n[Test Fragile] Manomissione rilevata: {tampered_detected} pixel marcati come alterati.")
    filtered_img = filters.bilateral_defense(dec_img)
    extracted_bits = wm.extract_robust(filtered_img, img_orig, n_bits=64)
    bit_errors = np.count_nonzero(payload_bits != extracted_bits)
    ber = (bit_errors / len(payload_bits)) * 100.0
    print(f"[Test Robusto] Estrazione ID post-filtro Bilaterale: Bit Error Rate (BER) = {ber:.2f}% ({bit_errors} errori su 64)")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=120)
    axes[0].imshow(img_orig, cmap="gray")
    axes[0].set_title("Originale")
    axes[0].axis("off")
    axes[1].imshow(img_watermarked, cmap="gray")
    axes[1].set_title(f"Dual Watermarked\nPSNR: {psnr(img_orig, img_watermarked):.2f} dB")
    axes[1].axis("off")
    axes[2].imshow(tampered_img, cmap="gray")
    axes[2].set_title("Manomissione Locale")
    axes[2].axis("off")
    axes[3].imshow(tamper_mask, cmap="hot")
    axes[3].set_title("Localizzazione Fragile\n(Tamper Mask)")
    axes[3].axis("off")
    plt.tight_layout()
    plt.savefig("risultati/test_dual_watermarking.png", bbox_inches="tight")
    plt.close()
    print("\nGrafico salvato in: risultati/test_dual_watermarking.png")

if __name__ == "__main__":
    main()