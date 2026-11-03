import numpy as np
import hashlib

class DualWatermark:
    def __init__(self, alpha):
        self.alpha = float(alpha)
        self.block_size = 8
        self.auth_key = b"SatWatermarkAuthKey2026!"
        self._init_dct_matrix()

    def _init_dct_matrix(self):
        N = self.block_size
        c = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            for j in range(N):
                if i == 0:
                    c[i, j] = 1.0 / np.sqrt(N)
                else:
                    c[i, j] = np.sqrt(2.0 / N) * np.cos((2 * j + 1) * i * np.pi / (2.0 * N))
        self.T = c
        self.T_inv = c.T

    def _dct2(self, block):
        return np.dot(self.T, np.dot(block, self.T_inv))

    def _idct2(self, block_coeff):
        return np.dot(self.T_inv, np.dot(block_coeff, self.T))

    def _block_hash(self, block, r, c):
        msb_data = (block & 0xFE).tobytes()
        coord_bytes = f"{r}_{c}".encode('ascii')
        digest = hashlib.sha256(self.auth_key + coord_bytes + msb_data).digest()
        return digest[0] & 0x01

    def embed_robust(self, img, payload_bits):
        h, w = img.shape
        bs = self.block_size
        img_f = img.astype(np.float64)
        n_bits = len(payload_bits)
        bit_idx = 0
        for r in range(0, h - bs + 1, bs):
            for c in range(0, w - bs + 1, bs):
                if bit_idx >= n_bits:
                    break
                block = img_f[r:r+bs, c:c+bs]
                coeff = self._dct2(block)
                bit = payload_bits[bit_idx]
                delta = self.alpha if bit == 1 else -self.alpha
                coeff[3, 4] += delta
                coeff[4, 3] -= delta
                img_f[r:r+bs, c:c+bs] = self._idct2(coeff)
                bit_idx += 1
            if bit_idx >= n_bits:
                break
        return np.clip(img_f, 0, 255).astype(np.uint8)

    def embed_fragile(self, img):
        h, w = img.shape
        bs = self.block_size
        wm_fragile = img.copy()
        for r in range(0, h - bs + 1, bs):
            for c in range(0, w - bs + 1, bs):
                block = wm_fragile[r:r+bs, c:c+bs]
                h_val = self._block_hash(block, r, c)
                block[0, 0] = (block[0, 0] & 0xFE) | h_val
        return wm_fragile

    def embed_dual(self, img, payload_bits):
        return self.embed_fragile(self.embed_robust(img, payload_bits))

    def extract_robust(self, received_img, original_img, n_bits):
        h, w = received_img.shape
        bs = self.block_size
        rx_f = received_img.astype(np.float64)
        extracted_bits = []
        bit_count = 0
        for r in range(0, h - bs + 1, bs):
            for c in range(0, w - bs + 1, bs):
                if bit_count >= n_bits:
                    break
                block_rx = rx_f[r:r+bs, c:c+bs]
                coeff_rx = self._dct2(block_rx)
                diff = coeff_rx[3, 4] - coeff_rx[4, 3]
                extracted_bits.append(1 if diff > 0 else 0)
                bit_count += 1
            if bit_count >= n_bits:
                break
        return np.array(extracted_bits, dtype=np.uint8)

    def detect_fragile(self, received_img):
        h, w = received_img.shape
        bs = self.block_size
        tamper_mask = np.zeros((h, w), dtype=np.uint8)
        for r in range(0, h - bs + 1, bs):
            for c in range(0, w - bs + 1, bs):
                block = received_img[r:r+bs, c:c+bs]
                expected_h = self._block_hash(block, r, c)
                actual_lsb = block[0, 0] & 1
                if expected_h != actual_lsb:
                    tamper_mask[r:r+bs, c:c+bs] = 255
        return tamper_mask