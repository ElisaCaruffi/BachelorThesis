import numpy as np

# =============================================================================
# 1. FILTRI DI DENOISING VETTORIZZATI (ZERO LOOP PIXEL, ZERO PADDING/CROP)
# =============================================================================

def lee_defense(img: np.ndarray, k: int = 7, cu: float = 0.523) -> np.ndarray:
    """
    Filtro di Lee per Speckle SAR vettorizzato (O(1) tramite integrale cumulativo).
    Zero padding esterno, zero crop, zero OpenCV: elabora 256x256 in millisecondi.
    """
    h, w = img.shape
    rad = k // 2
    img_f = img.astype(np.float64)

    # Matrice cumulativa per calcolo box-sum O(1)
    int_img = np.zeros((h + 1, w + 1), dtype=np.float64)
    int_img[1:, 1:] = np.cumsum(np.cumsum(img_f, axis=0), axis=1)

    int_sq = np.zeros((h + 1, w + 1), dtype=np.float64)
    int_sq[1:, 1:] = np.cumsum(np.cumsum(img_f**2, axis=0), axis=1)

    # Coordinate clamped native (supporto variabile ai bordi senza estensioni fittizie)
    r_idx = np.arange(h)
    c_idx = np.arange(w)
    r1 = np.maximum(0, r_idx - rad)
    r2 = np.minimum(h, r_idx + rad + 1)
    c1 = np.maximum(0, c_idx - rad)
    c2 = np.minimum(w, c_idx + rad + 1)

    r1_g, c1_g = np.meshgrid(r1, c1, indexing='ij')
    r2_g, c2_g = np.meshgrid(r2, c2, indexing='ij')

    counts = (r2_g - r1_g) * (c2_g - c1_g)

    # Somme locali estratte vettorialmente in un solo colpo
    sums = int_img[r2_g, c2_g] - int_img[r1_g, c2_g] - int_img[r2_g, c1_g] + int_img[r1_g, c1_g]
    sq_sums = int_sq[r2_g, c2_g] - int_sq[r1_g, c2_g] - int_sq[r2_g, c1_g] + int_sq[r1_g, c1_g]

    mean = sums / counts
    var = np.maximum(0.0, (sq_sums / counts) - (mean**2))

    cu2 = cu * cu
    ci2 = np.where(mean > 1e-5, var / (mean**2 + 1e-9), 0.0)
    weights = np.where(ci2 <= cu2, 0.0, 1.0 - (cu2 / (ci2 + 1e-9)))

    out = mean + weights * (img_f - mean)
    return np.clip(out, 0, 255).astype(np.uint8)


def median_defense(img: np.ndarray, k: int = 3) -> np.ndarray:
    """
    Filtro Mediano 2D vettorizzato con coordinate clamped.
    Zero loop per pixel, zero padding esterno, zero crop.
    """
    h, w = img.shape
    rad = k // 2
    shifts = []
    for di in range(-rad, rad + 1):
        for dj in range(-rad, rad + 1):
            r = np.clip(np.arange(h) + di, 0, h - 1)
            c = np.clip(np.arange(w) + dj, 0, w - 1)
            shifts.append(img[np.ix_(r, c)])
    
    stack = np.stack(shifts, axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def bilateral_defense(img: np.ndarray, d: int = 5, sigma_s: float = 3.0, sigma_r: float = 30.0) -> np.ndarray:
    """
    Filtro Bilaterale 2D vettorizzato per rumore gaussiano.
    """
    h, w = img.shape
    rad = d // 2
    img_f = img.astype(np.float64)
    two_sig_r2 = 2.0 * sigma_r * sigma_r
    two_sig_s2 = 2.0 * sigma_s * sigma_s

    out = np.zeros_like(img_f)
    w_sum = np.zeros_like(img_f)

    for di in range(-rad, rad + 1):
        for dj in range(-rad, rad + 1):
            r = np.clip(np.arange(h) + di, 0, h - 1)
            c = np.clip(np.arange(w) + dj, 0, w - 1)
            neighbor = img_f[np.ix_(r, c)]

            sp_w = np.exp(-(di**2 + dj**2) / two_sig_s2)
            rg_w = np.exp(-((neighbor - img_f)**2) / two_sig_r2)
            total_w = sp_w * rg_w

            out += neighbor * total_w
            w_sum += total_w

    out = np.where(w_sum > 0, out / w_sum, img_f)
    return np.clip(out, 0, 255).astype(np.uint8)


# =============================================================================
# 2. INPAINTING TILED AEAD VETTORIZZATO
# =============================================================================

def inpaint_tiles_defense(partial_img: np.ndarray, missing_mask: np.ndarray, tile_size: int = 32) -> np.ndarray:
    """
    Inpainting a blocchi per Tiled AEAD.
    """
    if not np.any(missing_mask):
        return partial_img

    reconstructed = partial_img.copy().astype(np.float64)
    valid_pixels = reconstructed[~missing_mask]
    global_mean = float(np.mean(valid_pixels)) if valid_pixels.size > 0 else 128.0

    h, w = partial_img.shape
    ts = tile_size

    for r in range(0, h, ts):
        for c in range(0, w, ts):
            r_end = min(r + ts, h)
            c_end = min(c + ts, w)

            tile_mask = missing_mask[r:r_end, c:c_end]
            if np.any(tile_mask):
                neighbors = []
                if r > 0 and not np.any(missing_mask[r - 1, c:c_end]):
                    neighbors.append(reconstructed[r - 1, c:c_end])
                if r_end < h and not np.any(missing_mask[r_end, c:c_end]):
                    neighbors.append(reconstructed[r_end, c:c_end])
                if c > 0 and not np.any(missing_mask[r:r_end, c - 1]):
                    neighbors.append(reconstructed[r:r_end, c - 1])
                if c_end < w and not np.any(missing_mask[r:r_end, c_end]):
                    neighbors.append(reconstructed[r:r_end, c_end])

                if neighbors:
                    fill_val = np.mean([np.mean(n) for n in neighbors])
                else:
                    fill_val = global_mean

                reconstructed[r:r_end, c:c_end][tile_mask] = fill_val

    return np.clip(reconstructed, 0, 255).astype(np.uint8)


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
