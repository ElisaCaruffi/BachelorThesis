import os
import numpy as np
import matplotlib.pyplot as plt
import secrets

# Import dei moduli reali del progetto
from watermark import DualWatermark
from chaotic_advanced import ChaoticAdvancedCrypto
from chaotic_map import logistic_map
from aes import AES
from fec_channel import NativeSatFEC
from aead import TiledAEAD
from attacks import gaussian, speckle
import filters

def run_complete_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_dir = os.path.join(base_dir, "Thesis", "img")
    output_dir = os.path.join(base_dir, "risultati_complessivi", "process")
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Cartella di output: {output_dir}")
    print(f"Cerco le immagini in: {img_dir}")
    
    # Configurazione degli attacchi specifici per dataset
    target_configs = [
        {"base": "sentinel", "attack_fn": lambda arr: gaussian(arr, 0.0, 0.003, 0.003), "attack_name": "Gaussiano"},
        {"base": "ssdd", "attack_fn": lambda arr: speckle(arr, 0.01, 0.003), "attack_name": "Speckle"}
    ]
    
    for cfg in target_configs:
        base_name = cfg["base"]
        img_path = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG", ".tif", ".tiff"]:
            potential_path = os.path.join(img_dir, base_name + ext)
            if os.path.exists(potential_path):
                img_path = potential_path
                img_name = base_name + ext
                break
                
        if not img_path:
            print(f"Attenzione: Immagine per '{base_name}' non trovata in {img_dir}. Salto...")
            continue
            
        print(f"\nElaborazione dell'immagine: {img_name}")
        prefix = base_name
        
        # 1. Caricamento robusto (gestione float e conversione in scala di grigi)
        arr = plt.imread(img_path)
        if arr.dtype == np.float32 or arr.dtype == np.float64:
            arr = (arr * 255).astype(np.uint8)
        if arr.ndim == 3:
            img_gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)
        else:
            img_gray = arr.astype(np.uint8)
            
        # Salvataggio originale
        plt.imsave(os.path.join(output_dir, f"{prefix}_00_original.png"), img_gray, cmap='gray')
        
        # 2. Watermark Doppio (Robust + Fragile)
        wm = DualWatermark(10.0)
        h, w = img_gray.shape
        n_bits = (h // 8) * (w // 8)
        payload_bits = np.ones(n_bits, dtype=np.uint8)
        img_dual = wm.embed_dual(img_gray, payload_bits)
        plt.imsave(os.path.join(output_dir, f"{prefix}_01_watermark_duale.png"), img_dual, cmap='gray')
        
        # 3. Permutazione Caotica
        adv = ChaoticAdvancedCrypto()
        img_scrambled, perm_idx = adv.chaotic_permute(img_dual, 12345)
        plt.imsave(os.path.join(output_dir, f"{prefix}_02_permutazione_caotica.png"), img_scrambled, cmap='gray')
        
        # 4. Cifratura AES con S-Box caotica dinamica
        sbox = logistic_map(x0=0.354123, r=3.9999)
        key = secrets.token_bytes(16)
        engine = AES(key, sbox)
        c_arr, orig_shape = engine.encrypt_image(img_scrambled)
        c_bytes = c_arr.tobytes()
        
        # Visualizzazione Ciphertext
        c_vis = c_arr[:img_gray.size].reshape(img_gray.shape).copy()
        plt.imsave(os.path.join(output_dir, f"{prefix}_03_cifratura_aes.png"), c_vis, cmap='gray')
        
        # =====================================================================
        # PIPELINE 1: FEC + Interleaving + Canale Attaccato + Filtri
        # =====================================================================
        fec = NativeSatFEC(32)
        tx_fec = fec.encode(c_bytes)
        tx_stream, orig_len, pad_len = fec.interleave(tx_fec)
        tx_mat = np.frombuffer(tx_stream, dtype=np.uint8).reshape(-1, 16)
        
        # Applicazione dell'attacco sul canale di trasmissione
        rx_mat_p1 = cfg["attack_fn"](tx_mat)
        
        # Salvataggio immagine del canale attaccato (Pipeline 1)
        attacked_vis_p1 = rx_mat_p1.flatten()[:img_gray.size].reshape(img_gray.shape).copy()
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_attacked_channel.png"), attacked_vis_p1, cmap='gray')
        
        # Decodifica FEC e Deinterleaving
        rx_stream = rx_mat_p1.flatten().tobytes()
        rx_deinterleaved = fec.deinterleave(rx_stream, orig_len, pad_len)
        recovered_c_bytes = fec.decode(rx_deinterleaved)[:len(c_bytes)]
        
        errors_rem = np.count_nonzero(
            np.frombuffer(c_bytes, dtype=np.uint8) != np.frombuffer(recovered_c_bytes, dtype=np.uint8)
        )
        
        c_rec_arr = np.frombuffer(recovered_c_bytes, dtype=np.uint8)
        
        # Immagine dopo FEC
        img_fec_vis = c_rec_arr[:img_gray.size].reshape(img_gray.shape).copy()
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_04_fec.png"), img_fec_vis, cmap='gray')
        
        # Subito decifrata (prima del restauro)
        dec_scrambled_p1 = engine.decrypt_image(c_rec_arr, orig_shape)
        dec_raw_p1 = adv.chaotic_inverse_permute(dec_scrambled_p1, perm_idx)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_05_subito_decifrata.png"), dec_raw_p1, cmap='gray')
        
        # Filtri di restauro finali
        if errors_rem > 0:
            if "sentinel" in prefix.lower():
                final_p1 = filters.median_defense(dec_raw_p1, k=3)
            else:
                final_p1 = filters.lee_defense(dec_raw_p1, k=7)
        else:
            final_p1 = dec_raw_p1.copy()
            
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_06_filtri_ristorati.png"), final_p1, cmap='gray')
        
        # =====================================================================
        # PIPELINE 2: AEAD + Inpainting
        # =====================================================================
        aead = TiledAEAD(key, sbox, 16)
        tiles, full_shape = aead.encrypt_and_tag(img_scrambled)
        
        attacked_tiles = []
        for t in tiles:
            c_tile_arr = np.frombuffer(t["cipher_bytes"], dtype=np.uint8).reshape(-1, 16)
            c_att = cfg["attack_fn"](c_tile_arr).flatten().tobytes()
            attacked_tiles.append({
                "r_start": t["r_start"], "r_end": t["r_end"],
                "c_start": t["c_start"], "c_end": t["c_end"],
                "shape": t["shape"],
                "cipher_bytes": c_att, "tag": t["tag"]
            })
            
        # Salvataggio canale attaccato (Pipeline 2)
        att_bytes = b"".join([at["cipher_bytes"] for at in attacked_tiles])
        attacked_vis_p2 = np.frombuffer(att_bytes, dtype=np.uint8)[:img_gray.size].reshape(img_gray.shape).copy()
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_attacked_channel.png"), attacked_vis_p2, cmap='gray')
        
        raw_decrypted, missing_mask, stats = aead.verify_and_decrypt(attacked_tiles, full_shape)
        
        # Immagine dopo AEAD
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_04_aead.png"), raw_decrypted, cmap='gray')
        
        # Subito decifrata (prima dell'inpainting)
        dec_raw_p2 = adv.chaotic_inverse_permute(raw_decrypted, perm_idx)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_05_subito_decifrata.png"), dec_raw_p2, cmap='gray')
        
        # Inpainting finale
        inpainted = filters.inpaint_tiles_defense(raw_decrypted, missing_mask, 16)
        final_p2 = adv.chaotic_inverse_permute(inpainted, perm_idx)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_06_inpainting.png"), final_p2, cmap='gray')

    print("\nElaborazione completata con successo! Controlla la cartella 'risultati_complessivi/process/'.")

if __name__ == "__main__":
    run_complete_pipeline()