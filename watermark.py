import numpy
import hashlib

class DualWatermark:
    def __init__(self, auth_key: bytes = b"SatDualKey2026!", alpha: float = 10.0):
        self.auth_key = auth_key
        self.alpha = alpha
        N = 8
        self.T = numpy.zeros((N, N), dtype=numpy.float64)
        for i in range(N):
            for j in range(N):
                c = numpy.sqrt(1.0 / N) if i == 0 else numpy.sqrt(2.0 / N)
                self.T[i, j] = c * numpy.cos((2 * j + 1) * i * numpy.pi / (2.0 * N))

    def _dct2(self, block: numpy.ndarray) -> numpy.ndarray:
        return numpy.dot(numpy.dot(self.T, block), self.T.T)

    def _idct2(self, block: numpy.ndarray) -> numpy.ndarray:
        return numpy.dot(numpy.dot(self.T.T, block), self.T)

    def embed_robust(self, img: numpy.ndarray, watermark_bits: numpy.ndarray) -> numpy.ndarray:
        h, w = img.shape
        marked = img.astype(numpy.float64).copy()
        bit_idx = 0
        n_bits = len(watermark_bits)
        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                if bit_idx >= n_bits:
                    break
                dct_block = self._dct2(marked[i:i + 8, j:j + 8])
                bit = watermark_bits[bit_idx]
                dct_block[3, 3] += self.alpha if bit == 1 else -self.alpha
                marked[i:i + 8, j:j + 8] = self._idct2(dct_block)
                bit_idx += 1
        return numpy.clip(marked, 0, 255).astype(numpy.uint8)

    def extract_robust(self, img: numpy.ndarray, orig_img: numpy.ndarray, n_bits: int) -> numpy.ndarray:
        h, w = img.shape
        extracted = []
        bit_idx = 0
        for i in range(0, h - 7, 8):
            for j in range(0, w - 7, 8):
                if bit_idx >= n_bits:
                    break
                b_inspected = self._dct2(img[i:i + 8, j:j + 8].astype(numpy.float64))
                b_orig = self._dct2(orig_img[i:i + 8, j:j + 8].astype(numpy.float64))
                extracted.append(1 if (b_inspected[3, 3] - b_orig[3, 3]) > 0 else 0)
                bit_idx += 1
        return numpy.array(extracted, dtype=numpy.uint8)

    def _block_hash(self, block: numpy.ndarray, r: int, c: int) -> int:
        msb_data = (block & 0xFC).tobytes()
        digest = hashlib.sha256(self.auth_key + f"{r}_{c}".encode('ascii') + msb_data).digest()
        return digest[0] & 0x03

    def embed_fragile(self, img: numpy.ndarray) -> numpy.ndarray:
        h, w = img.shape
        marked = img.copy()
        for i in range(0, h - 3, 4):
            for j in range(0, w - 3, 4):
                block = marked[i:i + 4, j:j + 4]
                h_val = self._block_hash(block, i, j)
                marked[i + 1, j + 1] = (block[1, 1] & 0xFC) | h_val
        return marked

    def detect_fragile(self, img: numpy.ndarray) -> numpy.ndarray:
        h, w = img.shape
        tamper_mask = numpy.zeros((h, w), dtype=numpy.uint8)
        for i in range(0, h - 3, 4):
            for j in range(0, w - 3, 4):
                block = img[i:i + 4, j:j + 4]
                stored_hash = block[1, 1] & 0x03
                calc_hash = self._block_hash(block, i, j)
                if stored_hash != calc_hash:
                    tamper_mask[i:i + 4, j:j + 4] = 255
        return tamper_mask

    def embed_dual(self, img: numpy.ndarray, robust_bits: numpy.ndarray) -> numpy.ndarray:
        return self.embed_fragile(self.embed_robust(img, robust_bits))