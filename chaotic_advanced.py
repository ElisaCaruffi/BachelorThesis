import hashlib
import numpy
from aes import AES

class ChaoticAdvancedCrypto:
    def __init__(self, master_seed: bytes = b"SatMasterMissionKey2026"):
        self.master_seed = master_seed

    @staticmethod
    def chaotic_permute(img: numpy.ndarray, seed: int = 42) -> tuple:
        h, w = img.shape
        n = h * w        
        # Inizializzazione della mappa caotica
        r = 3.999999
        x = ((seed % 100000) + 1) / 100001.0        
        # Generazione vettoriale dell'orbita caotica
        chaotic_seq = numpy.empty(n, dtype=numpy.float64)
        curr = x
        for i in range(n):
            curr = r * curr * (1.0 - curr)
            chaotic_seq[i] = curr
        # numpy.argsort genera una permutazione biunivoca perfetta in una frazione di secondo
        indices = numpy.argsort(chaotic_seq)        
        flat_img = img.flatten()
        permuted_flat = flat_img[indices]
        return permuted_flat.reshape(h, w), indices

    @staticmethod
    def chaotic_inverse_permute(permuted_img: numpy.ndarray, indices: numpy.ndarray) -> numpy.ndarray:
        h, w = permuted_img.shape
        flat = permuted_img.flatten()
        restored = numpy.empty(h * w, dtype=numpy.uint8)
        restored[indices] = flat
        return restored.reshape(h, w)

    def derive_frame_parameters(self, frame_data: numpy.ndarray, frame_id: int = 0) -> tuple:
        frame_hash = hashlib.sha256(frame_data.tobytes()).digest()
        seed_material = hashlib.sha256(self.master_seed + f"_{frame_id}_".encode('ascii') + frame_hash).digest()
        frame_key = seed_material[:16]
        seed_int = int.from_bytes(seed_material[16:], byteorder="big")
        x = (seed_int % 1000000) / 1000000.0
        if x <= 0.0 or x >= 1.0:
            x = 0.314159265
        r = 3.999 + ((seed_int >> 8) % 1000) * 1e-6
        # Warmup
        for _ in range(500):
            x = r * x * (1.0 - x)
        sbox_set = set()
        dynamic_sbox = []
        while len(dynamic_sbox) < 256:
            x = r * x * (1.0 - x)
            byte_val = int(numpy.floor(x * 1e6)) % 256
            if byte_val not in sbox_set:
                sbox_set.add(byte_val)
                dynamic_sbox.append(byte_val)
        return frame_key, dynamic_sbox, seed_int

"""
fonti:
    J. Fridrich, "Symmetric ciphers based on two-dimensional chaotic maps"
    G. Chen, Y. Mao, C. K. Chui, "A symmetric image encryption scheme based on 3D chaotic cat maps"
    C. K. Volos, I. M. Kyprianidis, I. N. Stouboulos, "Image encryption process based on chaotic synchronization phenomena"
    N. K. Pareek, V. Patidar, K. K. Sud, "Image encryption using chaotic logistic map"
"""