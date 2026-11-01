import numpy

# Number of Pixels Change Rate
"""
Indica la percentuale di pixel differenti tra due immagini.
"""
def npcr(img_cb: numpy.ndarray, img_ca: numpy.ndarray) -> float:
    if img_cb.shape != img_ca.shape:
        raise ValueError("Le immagini devono avere le stesse dimensioni.")    
    diff = numpy.where(img_cb != img_ca, 1.0, 0.0)
    return float((numpy.sum(diff) / img_cb.size) * 100.0)


# Unified Average Changing Intensity
"""
Misura la deviazione media assoluta di intensità tra due immagini.
"""
def uaci(img_cb: numpy.ndarray, img_ca: numpy.ndarray) -> float:
    if img_cb.shape != img_ca.shape:
        raise ValueError("Le immagini devono avere le stesse dimensioni.")
    abs_diff = numpy.abs(img_cb.astype(numpy.float64) - img_ca.astype(numpy.float64))
    return float((numpy.sum(abs_diff) / (img_cb.size * 255.0)) * 100.0)


# Mean Squared Error
def mse(img_p: numpy.ndarray, img_r: numpy.ndarray) -> float:
    return float(numpy.mean((img_p.astype(numpy.float64) - img_r.astype(numpy.float64)) ** 2))


# Peak Signal-to-Noise Ratio
"""
Indica la fedeltà dell'immagine decifrata rispetto all'originale.
- > 30 dB: buona qualità
- 20-30 dB: visibile degradazione ma dettagli ancora riconoscibili
- < 20 dB: severamente corrotta
"""
def psnr(img_p: numpy.ndarray, img_r: numpy.ndarray) -> float:
    err = mse(img_p, img_r)
    if err == 0:
        return float("inf")    
    max_pixel = 255.0
    return float(20.0 * numpy.log10(max_pixel / numpy.sqrt(err)))


# Shannon's entropy
"""
Un testo cifrato ideale presenta distribuzione uniforme dei valori (entropia ~ 8.0).
"""
def entropy(img_c: numpy.ndarray) -> float:
    # Calcolo dell'istogramma delle frequenze
    hist, _ = numpy.histogram(img_c.flatten(), bins=256, range=(0, 256), density=True)
    # Rimuove i valori nulli per evitare log2(0)
    hist = hist[hist > 0]
    return float(-numpy.sum(hist * numpy.log2(hist)))
    
    
## TEST ------------------------
if __name__ == "__main__":
    DIM = 512 
    test1 = numpy.random.randint(0, 256, (DIM, DIM), dtype=numpy.uint8)
    test2 = test1.copy()    
    test2[0, :100] = ((test2[0, :100].astype(numpy.int32) + 50) % 256).astype(numpy.uint8)

    print(f"--- TEST METRICHE SU MATRICE {DIM}x{DIM} ---")
    print(f"NPCR: {npcr(test1, test2):.4f}%")
    print(f"UACI: {uaci(test1, test2):.4f}%")
    print(f"PSNR: {psnr(test1, test2):.2f} dB")
    print(f"Entropia test1: {entropy(test1):.4f}")
