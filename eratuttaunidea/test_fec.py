import numpy as np
import secrets
import matplotlib.pyplot as plt

from aes import AES
import chaotic_map
from attacks import salt_and_pepper, speckle, gaussian
from metrics import psnr, mse, npcr
from fec_channel import NativeSatFEC

def main():
    print("TEST FEC AL 0.5%")
    session_key = secrets.token_bytes(16)
    sbox = chaotic_map.arnold_cat_map()
    cipher_engine = AES(master_key=session_key, custom_sbox=sbox)
    fec = NativeSatFEC(interleave_depth=32)
    y, x = np.ogrid[:256, :256]
    img_orig = ((np.sin(x / 10.0) + np.cos(y / 10.0)) * 60 + 128).astype(np.uint8)
    c_arr, orig_shape = cipher_engine.encrypt_image(img_orig)
    c_bytes = c_arr.tobytes()
    c_arr_2d = c_arr.reshape(-1, 16)
    c_attacked_direct = speckle(c_arr_2d, z=0.01, p=0.005).flatten()
    dec_no_fec = cipher_engine.decrypt_image(c_attacked_direct, original_shape=orig_shape)
    tx_fec = fec.encode(c_bytes)
    tx_interleaved, orig_len, pad_len = fec.interleave(tx_fec)
    tx_arr_2d = np.frombuffer(tx_interleaved, dtype=np.uint8).reshape(-1, 16)
    attacked_stream_2d = speckle(tx_arr_2d, z=0.01, p=0.005)
    rx_stream = attacked_stream_2d.flatten().tobytes()
    rx_deinterleaved = fec.deinterleave(rx_stream, orig_len, pad_len)
    recovered_c_bytes = fec.decode(rx_deinterleaved)
    c_recovered_arr = np.frombuffer(recovered_c_bytes[:len(c_bytes)], dtype=np.uint8)
    dec_with_fec = cipher_engine.decrypt_image(c_recovered_arr, original_shape=orig_shape)
    print("\nRisultati numerici:")
    print("-" * 65)
    print(f"SENZA FEC | PSNR: {psnr(img_orig, dec_no_fec):.2f} dB | MSE: {mse(img_orig, dec_no_fec):.2f} | NPCR: {npcr(img_orig, dec_no_fec):.2f}%")
    print(f"CON FEC   | PSNR: {psnr(img_orig, dec_with_fec):.2f} dB | MSE: {mse(img_orig, dec_with_fec):.2f} | NPCR: {npcr(img_orig, dec_with_fec):.2f}%")
    print("-" * 65)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=120)
    axes[0].imshow(img_orig, cmap="gray")
    axes[0].set_title("Originale")
    axes[0].axis("off")
    axes[1].imshow(dec_no_fec, cmap="gray")
    axes[1].set_title(f"Senza FEC (Speckle 0.5%)\nPSNR: {psnr(img_orig, dec_no_fec):.2f} dB")
    axes[1].axis("off")
    axes[2].imshow(dec_with_fec, cmap="gray")
    axes[2].set_title(f"Con FEC Nativo\nPSNR: {psnr(img_orig, dec_with_fec):.2f} dB")
    axes[2].axis("off")
    plt.tight_layout()
    plt.savefig("risultati/test_fec_nativo.png", bbox_inches="tight")
    plt.close()
    print("Grafico di verifica salvato in: risultati/test_fec_nativo.png")

if __name__ == "__main__":
    main()