import numpy

"""
Number of Pixels Change Rate
Indica la percentuale di pixel differenti tra due immagini.
numero pixel diversi / totali tutto per 100
non si sospettano attachi tra lo 0% e l'1%
"""
def npcr(img_cb: numpy.ndarray, img_ca: numpy.ndarray) -> float:
    if img_cb.shape != img_ca.shape:
        raise ValueError("Le immagini devono avere le stesse dimensioni.")    
    diff = numpy.where(img_cb != img_ca, 1.0, 0.0)
    return float((numpy.sum(diff) / img_cb.size) * 100.0)


"""
Unified Average Changing Intensity
Misura la deviazione media assoluta di intensità tra due immagini.
somma di tutte le deviazioni/ 255 tutto diviso pixel totali e poi per 100
tra 3% e 7%, ma sempre meglio vicino allo 0%
"""
def uaci(img_cb: numpy.ndarray, img_ca: numpy.ndarray) -> float:
    if img_cb.shape != img_ca.shape:
        raise ValueError("Le immagini devono avere le stesse dimensioni.")
    abs_diff = numpy.abs(img_cb.astype(numpy.float64) - img_ca.astype(numpy.float64))
    return float((numpy.sum(abs_diff) / (img_cb.size * 255.0)) * 100.0)


"""
Mean Squared Error
tra 1000 e 8000 danno grave
più vicina a 0 meglio è
"""
def mse(img_p: numpy.ndarray, img_r: numpy.ndarray) -> float:
    return float(numpy.mean((img_p.astype(numpy.float64) - img_r.astype(numpy.float64)) ** 2))


"""
Peak Signal-to-Noise Ratio
rapporto logaritmico in dB tra la potenza max del segnale e quella del rumore del disturbo
usa mse
tra 30 e 40 dB è fedele ma meglio sopra 40 dB
"""
def psnr(img_p: numpy.ndarray, img_r: numpy.ndarray) -> float:
    err = mse(img_p, img_r)
    if err == 0:
        return float("inf")    
    max_pixel = 255.0
    return float(20.0 * numpy.log10(max_pixel / numpy.sqrt(err)))


"""
Shannon's entropy
disordine delle informazione nel testo
tra 7.990 e 7.999 va bene
"""
def entropy(img_c: numpy.ndarray) -> float:
    # Calcolo dell'istogramma delle frequenze
    hist, _ = numpy.histogram(img_c.flatten(), bins=256, range=(0, 256), density=True)
    # Rimuove i valori nulli per evitare log2(0)
    hist = hist[hist > 0]
    return float(-numpy.sum(hist * numpy.log2(hist)))


"""
Bit Error Rate (BER)
Misura la percentuale di bit errati tra il payload originale e quello estratto.
"""
def ber(original_bits: numpy.ndarray, extracted_bits: numpy.ndarray) -> float:
    if original_bits.shape != extracted_bits.shape:
        raise ValueError("I vettori dei bit devono avere la stessa lunghezza.")
    errors = numpy.count_nonzero(original_bits != extracted_bits)
    return float((errors / original_bits.size) * 100.0)
    
"""
fonti:
npcr
    E. Biham, A. Shamir, "Differential Cryptanalysis of DES-like Cryptosystems"
    Y. Wu, J. P. Noonan, S. Agaian, "NPCR and UACI randomness tests for image encryption"
uaci
    Y. Wu, J. P. Noonan, S. Agaian, "NPCR and UACI randomness tests for image encryption"
    G. Chen, Y. Mao, C. K. Chui, "A symmetric image encryption scheme based on 3D chaotic cat maps"
mse
    R. C. Gonzalez, R. E. Woods, "Digital Image Processing"
    Standard IEEE
psnr
    Z. Wang, A. C. Bovik, "Mean squared error: Love it or leave it? A new look at Signal Fidelity Measures"
    Raccomandazioni ITU-R
shannon's entropy
    C. E. Shannon, "A Mathematical Theory of Communication"
    C. E. Shannon, "Communication Theory of Secrecy Systems"
ber

"""
