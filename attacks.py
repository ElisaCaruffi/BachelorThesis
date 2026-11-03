import numpy

"""
impulsive noise
pixel corrotti con x e y casuali = density/totali
50% salt, 50% pepper
"""
def salt_and_pepper(img_c: numpy.ndarray, density: float) -> numpy.ndarray:
    if density <= 0.0:
        return img_c.copy()
    # 2D image
    noisy = img_c.copy()
    tot_pixel = img_c.size
    # number of pixel that are going to be corrupted
    corr = int(density * tot_pixel)
    if corr == 0:
        return noisy
    # chooses random indexes to corrupt
    rand_index = numpy.random.choice(tot_pixel, corr, replace = False)
    coords = numpy.unravel_index(rand_idx, img_c.shape)    
    # generazione equiprobabile di sale (255) o pepe (0)
    s_p_values = numpy.random.choice(numpy.array([0, 255], dtype=numpy.uint8), size=corr)
    noisy[coords] = s_p_values    
    return noisy
    

"""
additive noise
C'(x, y) = clip( C(x, y) + n(x, y), 0, 255) dove n(x, y) ~ N(mean, standard_deviation^2)
p elementi dove ognuno ha associato un valore preso dall'equazione della gaussiana centrata su mean e ampiezza root of z * 255
"""
def gaussian(img_c: numpy.ndarray, mean: float, z: float, p: float) -> numpy.ndarray:
    if p <= 0.0 or z <= 0.0:
        return img_c.copy()
    noisy = img_c.copy().astype(numpy.float64)
    # frazione p di pixel da disturbare
    mask = numpy.random.rand(*img_c.shape) < p    
    sigma = numpy.sqrt(z) * 255.0
    noise = numpy.random.normal(mean * 255.0, sigma, img_c.shape)    
    # disturbo solo sui pixel selezionati
    noisy[mask] += noise[mask]
    return numpy.clip(noisy, 0, 255).astype(numpy.uint8)
    
    
"""
multiplicative noise
C'(x, y) = clip( C(x, y) + C(x, y) * n(x, y), 0, 255) dove n(x, y) è una variabile casuale gaussiana a media nulla: n(x, y) ~ N(0, z)
per ogni p elemento prende n di x e y
moltiplica n per C e poi la somma

z: varianza del rumore relativo (es. 0.02, 0.05)
"""
def speckle(img_c: numpy.ndarray, z: float, p: float) -> numpy.ndarray:
    if p <= 0.0 or z <= 0.0:
        return img_c.copy()
    noisy = img_c.copy().astype(numpy.float64)
    # frazione p di pixel da disturbare
    mask = numpy.random.rand(*img_c.shape) < p    
    sigma = numpy.sqrt(z)
    noise = numpy.random.normal(0.0, sigma, img_c.shape)    
    # disturbo solo sui pixel selezionati
    noisy[mask] += noisy[mask] * noise[mask]
    return numpy.clip(noisy, 0, 255).astype(numpy.uint8)

"""
fonti:
speckle
    J. W. Goodman, "Some fundamental properties of speckle",
    J. S. Lee, "Digital image enhancement and noise filtering by use of local statistics"
gaussian
    R. C. Gonzalez & R. E. Woods, "Digital Image Processing"
salt and pepper
    Cox et al., "Digital Watermarking and Steganography"
"""