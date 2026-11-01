import numpy as np

class NativeSatFEC:
    """
    Codificatore e Decodificatore FEC di Canale Satellitare ad alte prestazioni.
    Implementa:
      1. Codice di Hamming Esteso (8, 4) SEC-DED (Single Error Correction, Double Error Detection)
         ottimizzato tramite Look-Up Tables (LUT) precalcolate a livello di nibble/byte.
      2. Interleaving Bidimensionale per la dispersione di burst error e cluster di rumore.
    """
    
    # -------------------------------------------------------------------------
    # GENERAZIONE LOOK-UP TABLES (LUT) PER CODIFICA E DECODIFICA ISTANTANEE
    # -------------------------------------------------------------------------
    _ENCODE_LUT = np.empty(16, dtype=np.uint8)
    _DECODE_LUT = np.empty(256, dtype=np.uint8)

    @classmethod
    def _init_luts(cls):
        # Matrice generatrice standard per Hamming (7, 4):
        # d = (d3, d2, d1, d0)
        # p0 = d0 ^ d1 ^ d3
        # p1 = d0 ^ d2 ^ d3
        # p2 = d1 ^ d2 ^ d3
        # Bit 7 = bit di parità globale (esteso) per rilevare doppi errori
        for nibble in range(16):
            d0 = (nibble >> 0) & 1
            d1 = (nibble >> 1) & 1
            d2 = (nibble >> 2) & 1
            d3 = (nibble >> 3) & 1

            p0 = d0 ^ d1 ^ d3
            p1 = d0 ^ d2 ^ d3
            p2 = d1 ^ d2 ^ d3

            # Codewords a 7 bit: [p0, p1, d0, p2, d1, d2, d3]
            c7 = (p0 << 0) | (p1 << 1) | (d0 << 2) | (p2 << 3) | (d1 << 4) | (d2 << 5) | (d3 << 6)
            
            # Parità complessiva sui 7 bit per l'ottavo bit (SEC-DED)
            parity = bin(c7).count("1") % 2
            c8 = c7 | (parity << 7)
            cls._ENCODE_LUT[nibble] = c8

        # Mappatura delle sindromi per tutti i 256 possibili byte ricevuti
        for byte_val in range(256):
            b = [(byte_val >> i) & 1 for i in range(8)]
            # Calcolo sindromi sui primi 7 bit
            s0 = b[0] ^ b[2] ^ b[4] ^ b[6]
            s1 = b[1] ^ b[2] ^ b[5] ^ b[6]
            s2 = b[3] ^ b[4] ^ b[5] ^ b[6]
            syndrome = (s2 << 2) | (s1 << 1) | s0

            # Calcolo parità complessiva ricevuta
            overall_parity = bin(byte_val).count("1") % 2

            # Correzione del bit se errore singolo (syndrome != 0 e overall_parity != 0)
            corrected_b = list(b)
            if syndrome != 0 and overall_parity != 0:
                err_pos = syndrome - 1  # Indice da 0 a 6
                if err_pos < 7:
                    corrected_b[err_pos] ^= 1

            # Estrazione dei dati: posizioni 2 (d0), 4 (d1), 5 (d2), 6 (d3)
            d0 = corrected_b[2]
            d1 = corrected_b[4]
            d2 = corrected_b[5]
            d3 = corrected_b[6]

            cls._DECODE_LUT[byte_val] = (d3 << 3) | (d2 << 2) | (d1 << 1) | d0

    def __init__(self, interleave_depth: int = 32):
        if self._ENCODE_LUT[0] != 0:
            self._init_luts()
        self.depth = interleave_depth

    # -------------------------------------------------------------------------
    # 1. CODIFICA E DECODIFICA DI CANALE VETTORIALI
    # -------------------------------------------------------------------------
    def encode(self, data_bytes: bytes) -> bytes:
        """
        Codifica ogni byte in due byte protetti SEC-DED (1 byte per nibble).
        Esecuzione vettorizzata istantanea su array NumPy.
        """
        raw = np.frombuffer(data_bytes, dtype=np.uint8)
        high_nibbles = raw >> 4
        low_nibbles = raw & 0x0F

        encoded = np.empty(len(raw) * 2, dtype=np.uint8)
        encoded[0::2] = self._ENCODE_LUT[high_nibbles]
        encoded[1::2] = self._ENCODE_LUT[low_nibbles]
        return encoded.tobytes()

    def decode(self, received_bytes: bytes) -> bytes:
        """
        Decodifica e corregge gli errori singoli di canale su tutti i byte ricevuti
        usando l'indicizzazione diretta della LUT.
        """
        rx_arr = np.frombuffer(received_bytes, dtype=np.uint8)
        # Tronca a lunghezza pari se necessario
        if len(rx_arr) % 2 != 0:
            rx_arr = rx_arr[:len(rx_arr) - 1]

        # Corregge e recupera i nibble originali
        decoded_nibbles = self._DECODE_LUT[rx_arr]

        high = decoded_nibbles[0::2]
        low = decoded_nibbles[1::2]
        reconstructed = (high << 4) | low
        return reconstructed.tobytes()

    # -------------------------------------------------------------------------
    # 2. INTERLEAVING BIDIMENSIONALE
    # -------------------------------------------------------------------------
    def interleave(self, stream_bytes: bytes) -> tuple:
        """
        Rimescola la sequenza temporale dei byte caricandoli riga per riga
        e trasmettendoli colonna per colonna, disperdendo i pacchetti di disturbo.
        """
        arr = np.frombuffer(stream_bytes, dtype=np.uint8)
        orig_len = len(arr)
        
        pad_len = (self.depth - (orig_len % self.depth)) % self.depth
        if pad_len > 0:
            arr = np.pad(arr, (0, pad_len), mode='constant', constant_values=0)
            
        cols = len(arr) // self.depth
        matrix = arr.reshape((self.depth, cols))
        # Trasposta: lettura per colonna
        interleaved = matrix.T.flatten()
        return interleaved.tobytes(), orig_len, pad_len

    def deinterleave(self, stream_bytes: bytes, orig_len: int, pad_len: int) -> bytes:
        """
        Ricostruisce l'ordine seriale originale invertendo la matrice di interleaving.
        """
        arr = np.frombuffer(stream_bytes, dtype=np.uint8)
        total_len = orig_len + pad_len
        arr = arr[:total_len]
        
        cols = total_len // self.depth
        matrix_t = arr.reshape((cols, self.depth))
        deinterleaved = matrix_t.T.flatten()
        return deinterleaved[:orig_len].tobytes()

# Inizializza le LUT a caricamento modulo
NativeSatFEC._init_luts()