import numpy as np
import matplotlib.pyplot as plt
import secrets

import chaotic_map
from attacks import speckle, salt_and_pepper, gaussian
from metrics import psnr, mse
from aead import TiledAEAD

def main():
    session_key = secrets.token_bytes(16)
    sbox = chaotic_map.arnold_cat_map()
    aead = TiledAEAD(master_key=session_key, sbox=sbox, tile_size=32)
    y, x = np.ogrid[:256, :256]
    img_orig = ((np.sin(x / 10.0) + np.cos(y / 10.0)) * 55 + 128).astype(np.uint8)
    img_orig[60:110, 60:110] = 230  
    tiles_payload, full_shape = aead.encrypt_and_tag(img_orig)
    print(f"Frame cifrato in {len(tiles_payload)} tasselli ({aead.tile_size}x{aead.tile_size} px).")
    attacked_tiles = []
    for item in tiles_payload:
        c_bytes = item["cipher_bytes"]
        c_arr = np.frombuffer(c_bytes, dtype=np.uint8)
        c_arr_2d = c_arr.reshape(-1, 16)
        att_2d = speckle(c_arr_2d, z=0.01, p=0.005)        
        attacked_tiles.append({
            "row": item["row"],
            "col": item["col"],
            "shape": item["shape"],
            "cipher_bytes": att_2d.flatten().tobytes(),
            "tag": item["tag"]
        })
    raw_decrypted, missing_mask, stats = aead.verify_and_decrypt(attacked_tiles, full_shape)
    print("\n--- STATISTICHE RICEZIONE CANALE (p = 0.5%) ---")
    print(f"Tasselli Totali: {stats['total_tiles']}")
    print(f"Tasselli Integri Accettati: {stats['valid_tiles']}")
    print(f"Tasselli Corrotti Scartati: {stats['discarded_tiles']}")
    print(f"Superficie Salvata: {stats['integrity_ratio']:.2f}%")
    reconstructed_img = aead.inpaint_missing_tiles(raw_decrypted, missing_mask)
    psnr_raw = psnr(img_orig, raw_decrypted)
    psnr_inpainted = psnr(img_orig, reconstructed_img)
    print(f"\nPSNR Immagine con Buchi Neri: {psnr_raw:.2f} dB")
    print(f"PSNR Immagine Ricostruita con Filtro Spaziale: {psnr_inpainted:.2f} dB")
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=120)    
    axes[0].imshow(img_orig, cmap="gray")
    axes[0].set_title("Originale Trasmessa")
    axes[0].axis("off")
    axes[1].imshow(raw_decrypted, cmap="gray")
    axes[1].set_title(f"Tiled AEAD Ricevuta\n({stats['integrity_ratio']:.1f}% intatta, buchi scartati)")
    axes[1].axis("off")
    axes[2].imshow(missing_mask, cmap="Reds")
    axes[2].set_title(f"Maschera Scarti\n({stats['discarded_tiles']} tasselli persi)")
    axes[2].axis("off")
    axes[3].imshow(reconstructed_img, cmap="gray")
    axes[3].set_title(f"Post-Filtro Inpainting\nPSNR: {psnr_inpainted:.2f} dB")
    axes[3].axis("off")
    plt.tight_layout()
    plt.savefig("risultati/test_tiled_aead.png", bbox_inches="tight")
    plt.close()
    print("\nGrafico salvato in: risultati/test_tiled_aead.png")

if __name__ == "__main__":
    main()