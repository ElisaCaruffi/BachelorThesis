import os
import numpy as np
import matplotlib.pyplot as plt

# Import dei moduli reali forniti nel progetto
from watermark import DualWatermark
from chaotic_advanced import ChaoticAdvancedCrypto
from chaotic_map import logistic_map
from aes import AES
from fec_channel import NativeSatFEC
from aead import TiledAEAD
from attacks import gaussian, speckle, salt_and_pepper
from filters import lee_defense, median_defense, inpaint_tiles_defense

def run_complete_pipeline():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    img_dir = os.path.join(base_dir, "Thesis", "img")
    output_dir = os.path.join(base_dir, "risultati_complessivi", "process")
    
    os.makedirs(output_dir, exist_ok=True)
    
    image_names = ["sentinel.jpg", "ssdd.jpg"]
    
    for img_name in image_names:
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            print(f"Attenzione: Immagine non trovata a {img_path}. Salto...")
            continue
            
        print(f"Elaborazione dell'immagine: {img_name}")
        prefix = os.path.splitext(img_name)[0]
        
        # Caricamento e conversione in scala di grigi (8-bit numpy array)
        img_raw = plt.imread(img_path)
        if img_raw.ndim == 3:
            img_gray = np.dot(img_raw[...,:3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        else:
            img_gray = img_raw.astype(np.uint8)
            
        # Salvataggio immagine originale di partenza
        plt.imsave(os.path.join(output_dir, f"{prefix}_00_original.png"), img_gray, cmap='gray')
        
        # -----------------------------------------------------------------
        # 1. WATERMARK DOPPIO (Robust + Fragile)
        # -----------------------------------------------------------------
        watermarker = DualWatermark(alpha=15.0)
        h, w = img_gray.shape
        n_bits = (h // 8) * (w // 8)
        payload_bits = np.random.randint(0, 2, n_bits, dtype=np.uint8)
        
        img_dual = watermarker.embed_dual(img_gray, payload_bits)
        plt.imsave(os.path.join(output_dir, f"{prefix}_01_watermark_duale.png"), img_dual, cmap='gray')
        
        # -----------------------------------------------------------------
        # 2. PERMUTAZIONE CAOTICA (Chaotic Advanced)
        # -----------------------------------------------------------------
        crypto_adv = ChaoticAdvancedCrypto(master_seed=b"SatMasterMissionKey2026")
        permuted_img, indices = crypto_adv.chaotic_permute(img_dual, seed=42)
        plt.imsave(os.path.join(output_dir, f"{prefix}_02_permutazione_caotica.png"), permuted_img, cmap='gray')
        
        # -----------------------------------------------------------------
        # 3. CIFRATURA AES CON S-BOX DINAMICA DA MAPPA CAOTICA
        # -----------------------------------------------------------------
        custom_sbox = logistic_map(x0=0.354123, r=3.9999)
        frame_key, dynamic_sbox, seed_int = crypto_adv.derive_frame_parameters(permuted_img, frame_id=0)
        
        aes_engine = AES(master_key=frame_key, custom_sbox=dynamic_sbox)
        cipher_array, orig_shape = aes_engine.encrypt_image(permuted_img)
        
        cipher_vis = cipher_array[:h*w].reshape(h, w)
        plt.imsave(os.path.join(output_dir, f"{prefix}_03_cifratura_aes.png"), cipher_vis, cmap='gray')
        
        # -----------------------------------------------------------------
        # SIMULAZIONE CANALE DI TRASMISSIONE E ATTACCO SUL CIPHERTEXT
        # -----------------------------------------------------------------
        if "sentinel" in prefix.lower():
            attacked_vis = gaussian(cipher_vis, mean=0.0, z=0.02, p=0.1)
        else:
            attacked_vis = speckle(cipher_vis, z=0.05, p=0.15)
            
        # =================================================================
        # PIPELINE 1: FEC + INTERLEAVING + FILTRI DI RESTAURO
        # =================================================================
        fec_engine = NativeSatFEC(interleave_depth=32)
        raw_bytes = cipher_array.tobytes()
        encoded_bytes = fec_engine.encode(raw_bytes)
        interleaved_bytes, orig_len, pad_len = fec_engine.interleave(encoded_bytes)
        
        # Simulazione rumore sul canale interfoliato
        noisy_stream = bytearray(interleaved_bytes)
        np.random.seed(123)
        noise_indices = np.random.choice(len(noisy_stream), size=int(0.02 * len(noisy_stream)), replace=False)
        for idx in noise_indices:
            noisy_stream[idx] ^= 0xFF
            
        deinterleaved_bytes = fec_engine.deinterleave(bytes(noisy_stream), orig_len, pad_len)
        decoded_bytes = fec_engine.decode(deinterleaved_bytes)
        cleaned_cipher_array = np.frombuffer(decoded_bytes, dtype=np.uint8)
        
        # 1. Immagine dopo FEC
        img_fec_vis = cleaned_cipher_array[:h*w].reshape(h, w)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_04_fec.png"), img_fec_vis, cmap='gray')
        
        # 2. Subito decifrata (prima del restauro)
        decrypted_pipe1 = aes_engine.decrypt_image(cleaned_cipher_array, original_shape=orig_shape)
        restored_pipe1 = ChaoticAdvancedCrypto.chaotic_inverse_permute(decrypted_pipe1, indices)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_05_subito_decifrata.png"), restored_pipe1, cmap='gray')
        
        # 3. Filtri di restauro finali
        if "sentinel" in prefix.lower():
            filtered_img = median_defense(restored_pipe1, k=3)
        else:
            filtered_img = lee_defense(restored_pipe1, k=7)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe1_06_filtri_ristorati.png"), filtered_img, cmap='gray')
        
        # =================================================================
        # PIPELINE 2: AEAD + HMAC + INPAINTING
        # =================================================================
        aead_engine = TiledAEAD(master_key=frame_key, sbox=dynamic_sbox, tile_size=16)
        tiles_payload, full_shape = aead_engine.encrypt_and_tag(permuted_img)
        
        received_tiles = []
        np.random.seed(456)
        for tile in tiles_payload:
            if np.random.rand() < 0.05:
                corrupted_tile = tile.copy()
                corrupted_tile["tag"] = b'\x00' * len(tile["tag"])
                received_tiles.append(corrupted_tile)
            else:
                received_tiles.append(tile)
                
        aead_restored, missing_mask, stats = aead_engine.verify_and_decrypt(received_tiles, full_shape)
        
        # 1. Immagine dopo AEAD
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_04_aead.png"), aead_restored, cmap='gray')
        
        # 2. Subito decifrata (prima dell'inpainting)
        restored_pipe2 = ChaoticAdvancedCrypto.chaotic_inverse_permute(aead_restored, indices)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_05_subito_decifrata.png"), restored_pipe2, cmap='gray')
        
        # 3. Inpainting digitale sulle tile danneggiate/scartate
        inpainted_img = inpaint_tiles_defense(restored_pipe2, missing_mask, tile_size=16)
        plt.imsave(os.path.join(output_dir, f"{prefix}_pipe2_06_inpainting.png"), inpainted_img, cmap='gray')

if __name__ == "__main__":
    run_complete_pipeline()