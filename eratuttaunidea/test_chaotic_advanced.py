import numpy as np
import matplotlib.pyplot as plt

import chaotic_map
from aes import AES
from attacks import salt_and_pepper, speckle
from metrics import psnr, mse, npcr
import filters
from chaotic_advanced import ChaoticAdvancedCrypto

def main():
    adv_crypto = ChaoticAdvancedCrypto(master_seed=b"Sentinel2_SAR_Mission_Alpha")
    y, x = np.ogrid[:256, :256]
    img_orig = (np.sin(x / 8.0) * 100 + 128).astype(np.uint8)
    img_orig[60:140, 60:140] = 230
    static_key = b"StaticMasterKey!"
    static_sbox = chaotic_map.arnold_cat_map()
    engine_std = AES(master_key=static_key, custom_sbox=static_sbox)
    c_std, orig_shape = engine_std.encrypt_image(img_orig)
    c_std_att = salt_and_pepper(c_std.reshape(-1, 16), density=0.005).flatten()
    dec_std_raw = engine_std.decrypt_image(c_std_att, original_shape=orig_shape)
    dec_std_filtered = filters.median_defense(dec_std_raw, k=3)
    c_adv, orig_shape, frame_k, frame_sbox = adv_crypto.encrypt_frame(img_orig, frame_id=101)
    print(f"Frame 101 -> Chiave dinamica effimera: {frame_k.hex()}")
    print(f"Frame 101 -> Primi 5 byte S-Box dinamica: {frame_sbox[:5]}")
    c_adv_att = salt_and_pepper(c_adv.reshape(-1, 16), density=0.005).flatten()
    dec_adv_raw = adv_crypto.decrypt_frame(c_adv_att, orig_shape, frame_k, frame_sbox)
    dec_adv_filtered = filters.median_defense(dec_adv_raw, k=3)
    print("\n" + "=" * 75)
    print(f"{'Metodo':<35} | {'PSNR Grezzo':<12} | {'PSNR Filtrato (Mediano)':<20}")
    print("-" * 75)
    print(f"{'AES Standard (Blocchi compatti)':<35} | {psnr(img_orig, dec_std_raw):.2f} dB     | {psnr(img_orig, dec_std_filtered):.2f} dB")
    print(f"{'AES Caotico Avanzato (Disperso)':<35} | {psnr(img_orig, dec_adv_raw):.2f} dB     | {psnr(img_orig, dec_adv_filtered):.2f} dB")
    print("=" * 75)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=120)
    axes[0, 0].imshow(img_orig, cmap="gray")
    axes[0, 0].set_title("Originale")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(dec_std_raw, cmap="gray")
    axes[0, 1].set_title(f"Standard Grezza (Blocchi 16px)\nPSNR: {psnr(img_orig, dec_std_raw):.2f} dB")
    axes[0, 1].axis("off")
    axes[0, 2].imshow(dec_std_filtered, cmap="gray")
    axes[0, 2].set_title(f"Standard Filtrata (Residui)\nPSNR: {psnr(img_orig, dec_std_filtered):.2f} dB")
    axes[0, 2].axis("off")
    axes[1, 0].imshow(adv_crypto.arnold_permute(img_orig, rounds=3), cmap="gray")
    axes[1, 0].set_title("Spazio Pixel Permutato")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(dec_adv_raw, cmap="gray")
    axes[1, 1].set_title(f"Caotico Grezzo (Rumore Disperso)\nPSNR: {psnr(img_orig, dec_adv_raw):.2f} dB")
    axes[1, 1].axis("off")
    axes[1, 2].imshow(dec_adv_filtered, cmap="gray")
    axes[1, 2].set_title(f"Caotico Filtrato (Ripristino Alto)\nPSNR: {psnr(img_orig, dec_adv_filtered):.2f} dB")
    axes[1, 2].axis("off")
    plt.tight_layout()
    plt.savefig("risultati/test_caotico_avanzato.png", bbox_inches="tight")
    plt.close()
    print("\nGrafico comparativo salvato in: risultati/test_caotico_avanzato.png")

if __name__ == "__main__":
    main()