import os
import numpy

# S-Box Rijndael (o caotica personalizzata)
s_box = (
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
    0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
    0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
    0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
    0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
    0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
    0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
    0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
    0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
    0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
    0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
    0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
    0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
    0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
    0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
    0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
)

# Costanti di Round (Rcon)
k_round = (
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
    0x80, 0x1B, 0x36, 0x6C, 0xD8, 0xAB, 0x4D, 0x9A,
    0x2F, 0x5E, 0xBC, 0x63, 0xC6, 0x97, 0x35, 0x6A,
    0xD4, 0xB3, 0x7D, 0xFA, 0xEF, 0xC5, 0x91, 0x39,
)

# Moltiplicazione per 2 in GF(2^8)
xtime = lambda a: (((a << 1) ^ 0x1B) & 0xFF) if (a & 0x80) else (a << 1)

def bytes_matrix(text):
    return [list(text[i:i + 4]) for i in range(0, len(text), 4)]

def matrix_bytes(matrix):
    return bytes(sum(matrix, []))

def shift_rows(s):
    s[0][1], s[1][1], s[2][1], s[3][1] = s[1][1], s[2][1], s[3][1], s[0][1]
    s[0][2], s[1][2], s[2][2], s[3][2] = s[2][2], s[3][2], s[0][2], s[1][2]
    s[0][3], s[1][3], s[2][3], s[3][3] = s[3][3], s[0][3], s[1][3], s[2][3]

def inv_shift_rows(s):
    s[0][1], s[1][1], s[2][1], s[3][1] = s[3][1], s[0][1], s[1][1], s[2][1]
    s[0][2], s[1][2], s[2][2], s[3][2] = s[2][2], s[3][2], s[0][2], s[1][2]
    s[0][3], s[1][3], s[2][3], s[3][3] = s[1][3], s[2][3], s[3][3], s[0][3]

def add_round_key(s, k):
    for i in range(4):
        for j in range(4):
            s[i][j] ^= k[i][j]

def mix_single_column(a):
    t = a[0] ^ a[1] ^ a[2] ^ a[3]
    u = a[0]
    a[0] ^= t ^ xtime(a[0] ^ a[1])
    a[1] ^= t ^ xtime(a[1] ^ a[2])
    a[2] ^= t ^ xtime(a[2] ^ a[3])
    a[3] ^= t ^ xtime(a[3] ^ u)

def mix_columns(s):
    for i in range(4):
        mix_single_column(s[i])

def inv_mix_columns(s):
    for i in range(4):
        u = xtime(xtime(s[i][0] ^ s[i][2]))
        v = xtime(xtime(s[i][1] ^ s[i][3]))
        s[i][0] ^= u
        s[i][1] ^= v
        s[i][2] ^= u
        s[i][3] ^= v
    mix_columns(s)

class AES:
    def __init__(self, master_key: bytes, custom_sbox: list = None):
        assert len(master_key) == 16, "La master key deve essere di 16 byte."        
        if custom_sbox is not None:
            assert len(custom_sbox) == 256, "L'S-Box deve avere 256 elementi."
            self.s_box = list(custom_sbox)
        else:
            self.s_box = list(s_box)
            
        self.inv_s_box = [0] * 256
        for i, val in enumerate(self.s_box):
            self.inv_s_box[val] = i
        self.n_rounds = 10
        self._key_matrices = self._expand_key(master_key)

    def _sub_bytes(self, s):
        for i in range(4):
            for j in range(4):
                s[i][j] = self.s_box[s[i][j]]

    def _inv_sub_bytes(self, s):
        for i in range(4):
            for j in range(4):
                s[i][j] = self.inv_s_box[s[i][j]]

    def _expand_key(self, master_key):
        key_columns = bytes_matrix(master_key)
        iteration_size = 4
        i = 1
        while len(key_columns) < (self.n_rounds + 1) * 4:
            word = list(key_columns[-1])
            if len(key_columns) % iteration_size == 0:
                word.append(word.pop(0))                # RotWord
                word = [self.s_box[b] for b in word]       # SubWord
                word[0] ^= k_round[i]                     # XOR Rcon
                i += 1
            word = [a ^ b for a, b in zip(word, key_columns[-iteration_size])]
            key_columns.append(word)
        return [key_columns[4 * idx : 4 * (idx + 1)] for idx in range(len(key_columns) // 4)]

    def encrypt_block(self, plaintext: bytes) -> bytes:
        assert len(plaintext) == 16
        plain_state = bytes_matrix(plaintext)        
        add_round_key(plain_state, self._key_matrices[0])        
        for r in range(1, self.n_rounds):
            self._sub_bytes(plain_state)
            shift_rows(plain_state)
            mix_columns(plain_state)
            add_round_key(plain_state, self._key_matrices[r])            
        self._sub_bytes(plain_state)
        shift_rows(plain_state)
        add_round_key(plain_state, self._key_matrices[-1])
        return matrix_bytes(plain_state)

    def decrypt_block(self, ciphertext: bytes) -> bytes:
        assert len(ciphertext) == 16
        cipher_state = bytes_matrix(ciphertext)        
        add_round_key(cipher_state, self._key_matrices[-1])
        inv_shift_rows(cipher_state)
        self._inv_sub_bytes(cipher_state)        
        for r in range(self.n_rounds - 1, 0, -1):
            add_round_key(cipher_state, self._key_matrices[r])
            inv_mix_columns(cipher_state)
            inv_shift_rows(cipher_state)
            self._inv_sub_bytes(cipher_state)            
        add_round_key(cipher_state, self._key_matrices[0])
        return matrix_bytes(cipher_state)

    def encrypt_cfb(self, plaintext: bytes, iv: bytes) -> bytes:
        """Cifra i byte in modalità CFB usando solo encrypt_block."""
        assert len(iv) == 16, "L'IV deve essere di 16 byte."
        ciphertext = bytearray(len(plaintext))
        feedback = bytearray(iv)
        block_size = 16
        
        for i in range(0, len(plaintext), block_size):
            chunk = plaintext[i:i + block_size]
            encrypted_feedback = self.encrypt_block(bytes(feedback))
            cipher_chunk = bytes(b ^ encrypted_feedback[idx] for idx, b in enumerate(chunk))
            ciphertext[i:i + len(chunk)] = cipher_chunk
            feedback = bytearray(cipher_chunk + feedback[len(cipher_chunk):])
            
        return bytes(ciphertext)

    def decrypt_cfb(self, ciphertext: bytes, iv: bytes) -> bytes:
        """Decifra i byte in modalità CFB usando solo encrypt_block."""
        assert len(iv) == 16, "L'IV deve essere di 16 byte."
        plaintext = bytearray(len(ciphertext))
        feedback = bytearray(iv)
        block_size = 16
        
        for i in range(0, len(ciphertext), block_size):
            chunk = ciphertext[i:i + block_size]
            encrypted_feedback = self.encrypt_block(bytes(feedback))
            plain_chunk = bytes(b ^ encrypted_feedback[idx] for idx, b in enumerate(chunk))
            plaintext[i:i + len(chunk)] = plain_chunk
            feedback = bytearray(chunk + feedback[len(chunk):])
            
        return bytes(plaintext)

    def encrypt_image(self, img_array: numpy.ndarray) -> tuple[numpy.ndarray, tuple]:
        """Cifra un'immagine NumPy in modalità CFB generando un IV casuale."""
        flat = img_array.flatten()
        raw = flat.tobytes()
        orig_shape = img_array.shape        
        
        # Genera un IV casuale di 16 byte
        iv = os.urandom(16)
        
        # Padding PKCS#7 o padding standard a zeri/byte di lunghezza
        pad_len = 16 - (len(raw) % 16)
        padded_raw = raw + bytes([pad_len] * pad_len)        
        
        # Cifratura in CFB
        encrypted_bytes = self.encrypt_cfb(padded_raw, iv)
        
        # Prepariamo l'array finale salvando l'IV in testa (16 byte + dati cifrati)
        full_payload = iv + encrypted_bytes
        cipher_array = numpy.frombuffer(full_payload, dtype=numpy.uint8)
        
        self._last_shape = orig_shape
        return cipher_array, orig_shape

    def decrypt_image(self, cipher_array: numpy.ndarray, original_shape: tuple = None) -> numpy.ndarray:
        """Decifra un'immagine cifrata in CFB estraendo l'IV dalla testa dell'array."""
        raw_payload = cipher_array.flatten().tobytes()
        
        # Estrai l'IV (primi 16 byte) e il ciphertext vero e proprio
        iv = raw_payload[:16]
        ciphertext = raw_payload[16:]
        
        assert len(ciphertext) % 16 == 0, "I byte cifrati devono essere multipli di 16."        
        shape_to_restore = original_shape if original_shape is not None else getattr(self, "_last_shape", None)        
        
        # Decifratura in CFB
        out = bytearray(self.decrypt_cfb(ciphertext, iv))
        
        if shape_to_restore is not None:
            expected_bytes = int(numpy.prod(shape_to_restore))
            valid_bytes = out[:expected_bytes]
            return numpy.frombuffer(valid_bytes, dtype=numpy.uint8).reshape(shape_to_restore)        
        
        # Gestione del padding se non viene passata la shape
        pad_len = out[-1]
        if 1 <= pad_len <= 16:
            valid_bytes = out[:-pad_len]
        else:
            valid_bytes = out
        return numpy.frombuffer(valid_bytes, dtype=numpy.uint8)
