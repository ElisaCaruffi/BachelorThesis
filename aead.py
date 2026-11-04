import hmac
import hashlib
import numpy as np
from typing import Tuple, List, Dict
from aes import AES

class TiledAEAD:
    def __init__(self, master_key: bytes, sbox: list, tile_size: int = 16):
        kdf = hashlib.sha256(master_key).digest()
        self.k_enc = kdf[:16]
        self.k_mac = kdf[16:]
        self.tile_size = tile_size
        self.aes_engine = AES(master_key=self.k_enc, custom_sbox=sbox)

    def encrypt_and_tag(self, plain_img: np.ndarray) -> Tuple[List[Dict], tuple]:
        h, w = plain_img.shape
        ts = self.tile_size
        tiles_payload = []
        for r in range(0, h, ts):
            for c in range(0, w, ts):
                r_end = min(r + ts, h)
                c_end = min(c + ts, w)
                tile = plain_img[r:r_end, c:c_end]
                c_tile, t_shape = self.aes_engine.encrypt_image(tile)
                c_bytes = c_tile.tobytes()
                header = f"TILE_{r}_{c}_{r_end}_{c_end}".encode('ascii')
                tag = hmac.new(self.k_mac, header + c_bytes, hashlib.sha256).digest()
                tiles_payload.append({
                    "r_start": r, "r_end": r_end,
                    "c_start": c, "c_end": c_end,
                    "shape": t_shape,
                    "cipher_bytes": c_bytes,
                    "tag": tag
                })
        return tiles_payload, (h, w)

    def verify_and_decrypt(self, received_tiles: List[Dict], full_shape: tuple) -> Tuple[np.ndarray, np.ndarray, Dict]:
        h, w = full_shape
        restored_img = np.zeros((h, w), dtype=np.uint8)
        missing_mask = np.zeros((h, w), dtype=bool)
        valid_count = 0
        discarded_count = 0
        discarded_coords = []
        for item in received_tiles:
            r1, r2 = item["r_start"], item["r_end"]
            c1, c2 = item["c_start"], item["c_end"]
            header = f"TILE_{r1}_{c1}_{r2}_{c2}".encode('ascii')
            computed_tag = hmac.new(self.k_mac, header + item["cipher_bytes"], hashlib.sha256).digest()
            if hmac.compare_digest(computed_tag, item["tag"]):
                c_arr = np.frombuffer(item["cipher_bytes"], dtype=np.uint8)
                dec_tile = self.aes_engine.decrypt_image(c_arr, original_shape=item["shape"])
                restored_img[r1:r2, c1:c2] = dec_tile
                valid_count += 1
            else:
                restored_img[r1:r2, c1:c2] = 0
                missing_mask[r1:r2, c1:c2] = True
                discarded_count += 1
                discarded_coords.append((r1, c1))
        stats = {
            "total_tiles": len(received_tiles),
            "valid_tiles": valid_count,
            "discarded_tiles": discarded_count,
            "integrity_ratio": (valid_count / len(received_tiles)) * 100.0,
            "discarded_coords": discarded_coords
        }
        return restored_img, missing_mask, stats

"""
fonti:
    M. Bellare e C. Namprempre, "Authenticated Encryption: Relations among notions and analysis of the generic composition paradigm"
    P. Rogaway, "Authenticated-Encryption with Associated-Data"
    NIST Special Publication 800-38D, "Recommendation for Block Cipher Modes of Operation: Galois/Counter Mode (GCM)"
    E. Bertino, B. Carminati, E. Ferrari, B. Thuraisingham, A. Gupta, "Selective and authentic dissemination of spatial data in mobile environments"
    A. C. Basso, C. Gehrmann, "Robust Authenticated Encryption for Fragile Networked Systems"
"""