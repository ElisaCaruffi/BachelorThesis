import numpy

def lee_defense(img: numpy.ndarray, k: int = 7, cu: float = 0.523) -> numpy.ndarray:
    h, w = img.shape
    rad = k // 2
    img_f = img.astype(numpy.float64)
    int_img = numpy.zeros((h + 1, w + 1), dtype=numpy.float64)
    int_img[1:, 1:] = numpy.cumsum(numpy.cumsum(img_f, axis=0), axis=1)
    int_sq = numpy.zeros((h + 1, w + 1), dtype=numpy.float64)
    int_sq[1:, 1:] = numpy.cumsum(numpy.cumsum(img_f**2, axis=0), axis=1)
    r_idx = numpy.arange(h)
    c_idx = numpy.arange(w)
    r1 = numpy.maximum(0, r_idx - rad)
    r2 = numpy.minimum(h, r_idx + rad + 1)
    c1 = numpy.maximum(0, c_idx - rad)
    c2 = numpy.minimum(w, c_idx + rad + 1)
    r1_g, c1_g = numpy.meshgrid(r1, c1, indexing='ij')
    r2_g, c2_g = numpy.meshgrid(r2, c2, indexing='ij')
    counts = (r2_g - r1_g) * (c2_g - c1_g)
    sums = int_img[r2_g, c2_g] - int_img[r1_g, c2_g] - int_img[r2_g, c1_g] + int_img[r1_g, c1_g]
    sq_sums = int_sq[r2_g, c2_g] - int_sq[r1_g, c2_g] - int_sq[r2_g, c1_g] + int_sq[r1_g, c1_g]
    mean = sums / counts
    var = numpy.maximum(0.0, (sq_sums / counts) - (mean**2))
    cu2 = cu * cu
    ci2 = numpy.where(mean > 1e-5, var / (mean**2 + 1e-9), 0.0)
    weights = numpy.where(ci2 <= cu2, 0.0, 1.0 - (cu2 / (ci2 + 1e-9)))
    out = mean + weights * (img_f - mean)
    return numpy.clip(out, 0, 255).astype(numpy.uint8)


def median_defense(img: numpy.ndarray, k: int = 3) -> numpy.ndarray:
    h, w = img.shape
    rad = k // 2
    shifts = []
    for di in range(-rad, rad + 1):
        for dj in range(-rad, rad + 1):
            r = numpy.clip(numpy.arange(h) + di, 0, h - 1)
            c = numpy.clip(numpy.arange(w) + dj, 0, w - 1)
            shifts.append(img[numpy.ix_(r, c)])    
    stack = numpy.stack(shifts, axis=0)
    return numpy.median(stack, axis=0).astype(numpy.uint8)


def bilateral_defense(img: numpy.ndarray, d: int = 5, sigma_s: float = 3.0, sigma_r: float = 30.0) -> numpy.ndarray:
    h, w = img.shape
    rad = d // 2
    img_f = img.astype(numpy.float64)
    two_sig_r2 = 2.0 * sigma_r * sigma_r
    two_sig_s2 = 2.0 * sigma_s * sigma_s
    out = numpy.zeros_like(img_f)
    w_sum = numpy.zeros_like(img_f)
    for di in range(-rad, rad + 1):
        for dj in range(-rad, rad + 1):
            r = numpy.clip(numpy.arange(h) + di, 0, h - 1)
            c = numpy.clip(numpy.arange(w) + dj, 0, w - 1)
            neighbor = img_f[numpy.ix_(r, c)]
            sp_w = numpy.exp(-(di**2 + dj**2) / two_sig_s2)
            rg_w = numpy.exp(-((neighbor - img_f)**2) / two_sig_r2)
            total_w = sp_w * rg_w
            out += neighbor * total_w
            w_sum += total_w
    out = numpy.where(w_sum > 0, out / w_sum, img_f)
    return numpy.clip(out, 0, 255).astype(numpy.uint8)


def inpaint_tiles_defense(img, missing_mask, tile_size):
    reconstructed = img.copy()
    h, w = img.shape
    valid_mask = (missing_mask == 0)    
    # Se non c'è nessun pixel valido in tutta l'immagine (caso estremo), usa la media grezza
    if not numpy.any(valid_mask):
        return numpy.full((h, w), 128, dtype=numpy.uint8)
    global_median = float(numpy.median(img[valid_mask]))
    for r in range(0, h, tile_size):
        for c in range(0, w, tile_size):
            r_end = min(r + tile_size, h)
            c_end = min(c + tile_size, w)
            # Se il tassello è corrotto/scartato
            if numpy.any(missing_mask[r:r_end, c:c_end]):
                # Finestra di ricerca allargata per trovare tasselli sani circostanti
                r0 = max(0, r - tile_size)
                r1 = min(h, r_end + tile_size)
                c0 = max(0, c - tile_size)
                c1 = min(w, c_end + tile_size)
                local_valid = valid_mask[r0:r1, c0:c1]
                if numpy.any(local_valid):
                    fill_val = numpy.mean(img[r0:r1, c0:c1][local_valid])
                else:
                    fill_val = global_median
                reconstructed[r:r_end, c:c_end] = fill_val
    return numpy.clip(reconstructed, 0, 255).astype(numpy.uint8)


"""
def mean_defense(img: numpy.ndarray, k: int = 3) -> numpy.ndarray:
    windows = aux(img.astype(numpy.float64), k)
    filtered = numpy.mean(windows, axis=0)
    return numpy.clip(filtered, 0, 255).astype(numpy.uint8)


def gaussian_defense(img: numpy.ndarray, k: int = 3, sigma: float = 1.0) -> numpy.ndarray:
    # gauss kernel
    pad_w = k // 2
    ax = numpy.arange(-pad_w, pad_w + 1)
    xx, yy = numpy.meshgrid(ax, ax)
    kernel = numpy.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    kernel = kernel / numpy.sum(kernel)
    weights = kernel.flatten()
    windows = aux(img.astype(numpy.float64), k)
    filtered = numpy.tensordot(weights, windows, axes=(0, 0))
    return numpy.clip(filtered, 0, 255).astype(numpy.uint8)
"""

"""
fonti:
lee
    J. S. Lee, "Digital image enhancement and noise filtering by use of local statistics"
    J. W. Goodman, "Some fundamental properties of speckle"
bilateral
    C. Tomasi e R. Manduchi, "Bilateral Filtering for Gray and Color Images"
    R. C. Gonzalez e R. E. Woods, "Digital Image Processing"
median
    J. W. Tukey, "Exploratory Data Analysis"
    T. S. Huang, G. J. Yang e G. Y. Tang, "A fast two-dimensional median filtering algorithm"
    I. Pitas e A. N. Venetsanopoulos, "Nonlinear Digital Filters: Principles and Applications"
inpaint tiles
    M. Bertalmio, G. Sapiro, V. Caselles e C. Ballester, "Image Inpainting"
    A. Criminisi, P. Pérez e K. Toyama, "Region filling and exemplar-based image inpainting"

"""