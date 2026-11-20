import os
import secrets
import numpy as np
import matplotlib.pyplot as plt

from watermark import DualWatermark
from chaotic_advanced import ChaoticAdvancedCrypto
from chaotic_map import logistic_map
from aes import AES
from fec_channel import NativeSatFEC
from aead import TiledAEAD
from attacks import gaussian, speckle
import filters


def _to_gray_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32 or arr.dtype == np.float64:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    if arr.ndim == 3:
        gray = (
            0.299 * arr[:, :, 0]
            + 0.587 * arr[:, :, 1]
            + 0.114 * arr[:, :, 2]
        )
        return np.clip(gray, 0, 255).astype(np.uint8)
    return arr.astype(np.uint8)


def _fit_to_shape(arr_1d: np.ndarray, target_shape: tuple[int, int], fallback: np.ndarray) -> np.ndarray:
    needed = target_shape[0] * target_shape[1]
    if arr_1d.size >= needed:
        return arr_1d[:needed].reshape(target_shape).copy()
    padded = np.zeros(needed, dtype=np.uint8)
    padded[: arr_1d.size] = arr_1d
    return np.where(padded.reshape(target_shape) > 0, padded.reshape(target_shape), fallback)


def run_complete_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_dir = os.path.join(base_dir, "Thesis", "img")
    output_dir = os.path.join(base_dir, "risultati_complessivi", "process")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")
    print(f"Searching images in: {img_dir}")

    target_configs = [
        {
            "base": "sentinel",
            "attack_fn": lambda arr: gaussian(arr, 0.0, 0.003, 0.003),
            "attack_name": "Gaussian",
        },
        {
            "base": "ssdd",
            "attack_fn": lambda arr: speckle(arr, 0.01, 0.003),
            "attack_name": "Speckle",
        },
    ]

    extensions = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".tif", ".tiff"]

    for cfg in target_configs:
        base_name = cfg["base"]
        attack_name = cfg["attack_name"]
        img_path = None
        img_name = None

        for ext in extensions:
            potential_path = os.path.join(img_dir, base_name + ext)
            if os.path.exists(potential_path):
                img_path = potential_path
                img_name = base_name + ext
                break

        if not img_path:
            print(f"Warning: Image for '{base_name}' not found in {img_dir}. Skipping...")
            continue

        print(f"\nProcessing image: {img_name} (Attack: {attack_name})...")
        prefix = base_name

        # 1. Load and convert to 8-bit grayscale
        raw_arr = plt.imread(img_path)
        img_gray = _to_gray_uint8(raw_arr)
        h, w = img_gray.shape
        plt.imsave(os.path.join(output_dir, f"{prefix}_00_original.png"), img_gray, cmap="gray")

        # 2. Dual Watermark embedding
        wm = DualWatermark(10.0)
        n_bits = max(1, (h // 8) * (w // 8))
        payload_bits = np.ones(n_bits, dtype=np.uint8)
        img_dual = wm.embed_dual(img_gray, payload_bits)
        plt.imsave(os.path.join(output_dir, f"{prefix}_01_watermark_duale.png"), img_dual, cmap="gray")

        # 3. Chaotic permutation
        adv = ChaoticAdvancedCrypto()
        perm_seed = 12345
        img_scrambled, perm_idx = adv.chaotic_permute(img_dual, perm_seed)
        plt.imsave(os.path.join(output_dir, f"{prefix}_02_permutazione_caotica.png"), img_scrambled, cmap="gray")

        # 4. AES encryption with chaotic S-Box
        sbox = logistic_map(x0=0.354123, r=3.9999)
        key = secrets.token_bytes(16)
        engine = AES(key, sbox)
        c_arr, orig_shape = engine.encrypt_image(img_scrambled)
        c_bytes = c_arr.tobytes()

        c_vis = _fit_to_shape(np.frombuffer(c_bytes, dtype=np.uint8), (h, w), img_gray)
        plt.imsave(os.path.join(output_dir, f"{prefix}_03_cifratura_aes.png"), c_vis, cmap="gray")

        # =====================================================================
        # PIPELINE 1: FEC + Interleaving + Channel Attack + Restoration Filters
        # =====================================================================
        fec = NativeSatFEC(32)
        tx_fec = fec.encode(c_bytes)
        tx_stream, orig_len, pad_len = fec.interleave(tx_fec)
        tx_mat = np.frombuffer(tx_stream, dtype=np.uint8).reshape(-1, 16)

        rx_mat_p1 = cfg["attack_fn"](tx_mat)
        attacked_vis_p1 = _fit_to_shape(rx_mat_p1.flatten(), (h, w), img_gray)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_attacked_channel.png"), attacked_vis_p1, cmap="gray")

        rx_stream = rx_mat_p1.flatten().tobytes()
        rx_deinterleaved = fec.deinterleave(rx_stream, orig_len, pad_len)
        decoded_bytes = fec.decode(rx_deinterleaved)
        recovered_c_bytes = decoded_bytes[: len(c_bytes)] if len(decoded_bytes) >= len(c_bytes) else c_bytes

        c_rec_arr = np.frombuffer(recovered_c_bytes, dtype=np.uint8)
        img_fec_vis = _fit_to_shape(c_rec_arr, (h, w), img_gray)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_04_fec.png"), img_fec_vis, cmap="gray")

        errors_rem = int(np.count_nonzero(np.frombuffer(c_bytes, dtype=np.uint8) != c_rec_arr))

        dec_scrambled_p1 = engine.decrypt_image(c_rec_arr, orig_shape)
        dec_raw_p1 = adv.chaotic_inverse_permute(dec_scrambled_p1, perm_idx)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_05_subito_decifrata.png"), dec_raw_p1, cmap="gray")

        if errors_rem > 0:
            if "sentinel" in prefix.lower():
                final_p1 = filters.median_defense(dec_raw_p1, k=3)
            else:
                final_p1 = filters.lee_defense(dec_raw_p1, k=7)
        else:
            final_p1 = dec_raw_p1.copy()

        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_06_filtri_ristorati.png"), final_p1, cmap="gray")

        # =====================================================================
        # PIPELINE 2: Tiled AEAD + Inverse Permutation + Spatial Inpainting
        # =====================================================================
        aead = TiledAEAD(key, sbox, 16)
        tiles, full_shape = aead.encrypt_and_tag(img_scrambled)

        attacked_tiles = []
        for t in tiles:
            c_tile_arr = np.frombuffer(t["cipher_bytes"], dtype=np.uint8).reshape(-1, 16)
            c_att = cfg["attack_fn"](c_tile_arr).flatten().tobytes()
            attacked_tiles.append({
                "r_start": t["r_start"],
                "r_end": t["r_end"],
                "c_start": t["c_start"],
                "c_end": t["c_end"],
                "shape": t["shape"],
                "cipher_bytes": c_att,
                "tag": t["tag"],
            })

        att_bytes = b"".join([at["cipher_bytes"] for at in attacked_tiles])
        attacked_vis_p2 = _fit_to_shape(np.frombuffer(att_bytes, dtype=np.uint8), (h, w), img_gray)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_attacked_channel.png"), attacked_vis_p2, cmap="gray")

        raw_decrypted, missing_mask, _ = aead.verify_and_decrypt(attacked_tiles, full_shape)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_04_aead.png"), raw_decrypted, cmap="gray")

        dec_raw_p2 = adv.chaotic_inverse_permute(raw_decrypted, perm_idx)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_05_subito_decifrata.png"), dec_raw_p2, cmap="gray")

        mask_arr = np.asarray(missing_mask, dtype=np.uint8)
        if mask_arr.shape == raw_decrypted.shape:
            unpermuted_mask = adv.chaotic_inverse_permute(mask_arr, perm_idx) > 0
        else:
            unpermuted_mask = missing_mask

        final_p2 = filters.inpaint_tiles_defense(dec_raw_p2, unpermuted_mask, 16)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_06_inpainting.png"), final_p2, cmap="gray")

    print("\nProcessing completed successfully! Check 'risultati_complessivi/process/'.")


if __name__ == "__main__":
    run_complete_pipeline()