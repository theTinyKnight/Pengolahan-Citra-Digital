"""Pipeline inferensi yang disalin dari notebook Tubes_PCD_NMAX_uji_normalisasi.ipynb.

Parameter praproses, segmentasi, dan ekstraksi fitur HARUS sama dengan saat training,
jadi jangan ubah konstanta di bawah tanpa melatih ulang model.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from skimage.feature import graycomatrix, graycoprops

SEED = 42
IMG_SIZE = 224
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
H_BINS = (8, 8, 8)       # histogram HSV 3D -> 512 bin
GLCM_LEVELS = 32
GLCM_PROPS = ['contrast', 'homogeneity', 'energy', 'correlation']

SEG_METHOD = 'kmeans_grabcut'
SEG_K = 3
SEG_L_WEIGHT = 0.5
SEG_BORDER = 0.08
SEG_CENTER = 0.50
SEG_GC_ITER = 3
SEG_MIN_FRAC = 0.05
SEG_KEEP_RATIO = 0.20

# Urutan kelas saat training (sorted nama folder, 3 kelas dibuang). Dipakai bila file model tidak menyimpannya.
DEFAULT_CLASSES = ['Ayam Goreng', 'Gado-Gado', 'Ikan Goreng', 'Mie Goreng', 'Nasi Goreng',
                   'Nasi Padang', 'Rawon', 'Rendang', 'Sate', 'Soto']


# ---------------------------------------------------------------- praproses & segmentasi
def preprocess(img_bgr, use_blur=True):
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    if use_blur:
        img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


def _seg_otsu(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    _, m = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL)


def _kmeans_lab_init(img_bgr):
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= SEG_L_WEIGHT
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(SEED)
    _, lbl, _ = cv2.kmeans(lab.reshape(-1, 3), SEG_K, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(h, w)
    b = max(1, int(SEG_BORDER * min(h, w)))
    ring = np.ones((h, w), bool)
    ring[b:-b, b:-b] = False
    bg_id = np.bincount(lbl[ring], minlength=SEG_K).argmax()
    return (lbl != bg_id).astype(np.uint8), lbl, bg_id


def _grabcut_refine(img_bgr, fg0, lbl, bg_id):
    h, w = fg0.shape
    gc = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[fg0 == 1] = cv2.GC_PR_FGD
    b = max(1, int(SEG_BORDER * min(h, w)))
    gc[:b, :] = gc[-b:, :] = gc[:, :b] = gc[:, -b:] = cv2.GC_BGD
    my, mx = int(h * (1 - SEG_CENTER) / 2), int(w * (1 - SEG_CENTER) / 2)
    core = np.zeros((h, w), bool)
    core[my:h - my, mx:w - mx] = True
    gc[core & (fg0 == 1)] = cv2.GC_FGD
    if not ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).any():
        return fg0
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img_bgr, gc, None, bgd, fgd, SEG_GC_ITER, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fg0
    return ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8)


def _clean_mask(m01):
    m = m01.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= SEG_KEEP_RATIO * areas.max()]
    m = np.isin(cc, keep).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, cv2.FILLED)
    return out


def segment(img_bgr, use_seg=True, method=None, return_steps=False):
    """Mask uint8 {0,255}. return_steps=True juga mengembalikan dict tahapan untuk divisualisasikan."""
    method = method or SEG_METHOD
    full = np.full(img_bgr.shape[:2], 255, np.uint8)
    steps = {'fallback': None}

    def done(m):
        return (m, steps) if return_steps else m

    if not use_seg:
        return done(full)
    if method == 'otsu':
        m = _seg_otsu(img_bgr)
        steps['otsu'] = m
    else:
        fg0, lbl, bg_id = _kmeans_lab_init(img_bgr)
        steps.update(kmeans_labels=lbl, bg_id=bg_id, kmeans_fg=fg0)
        if fg0.mean() < SEG_MIN_FRAC:
            steps['fallback'] = 'Klaster objek K-means < 5% citra, jadi seluruh citra dipakai.'
            return done(full)
        gc = _grabcut_refine(img_bgr, fg0, lbl, bg_id)
        steps['grabcut'] = gc
        m = _clean_mask(gc)
    if m.mean() / 255 < SEG_MIN_FRAC:
        steps['fallback'] = 'Mask akhir < 5% citra, jadi seluruh citra dipakai.'
        return done(full)
    return done(m)


# ---------------------------------------------------------------- fitur
def color_hist(img_bgr, mask):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], mask, H_BINS, [0, 180, 0, 256, 0, 256]).flatten()
    return h / (h.sum() + 1e-12)


def glcm_feats(img_bgr, mask):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(mask > 0)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g, m = g[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    q = (g.astype(np.float32) / 256 * (GLCM_LEVELS - 1)).astype(np.uint8) + 1
    q[m == 0] = 0
    P = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                     levels=GLCM_LEVELS + 1, symmetric=True, normed=False)
    P = P[1:, 1:, :, :].astype(np.float64)
    s = P.sum(axis=(0, 1), keepdims=True)
    s[s == 0] = 1
    P = P / s
    return np.array([graycoprops(P, p).mean() for p in GLCM_PROPS])


def extract_from_array(img_bgr, use_blur=True, use_seg=True, seg_method=None):
    """Seperti extract() di notebook, tapi menerima array BGR (hasil upload), bukan path."""
    img = preprocess(img_bgr, use_blur)
    mask, steps = segment(img, use_seg, seg_method, return_steps=True)
    return {'img': img, 'mask': mask, 'steps': steps,
            'H': color_hist(img, mask), 'G': glcm_feats(img, mask)}


# ---------------------------------------------------------------- Model A
class PrototypeClassifier:
    """Sama dengan class di notebook (dibutuhkan agar model_a.joblib bisa di-unpickle)."""
    def __init__(self, w_grid=(0.3, 0.5, 0.7), standardize=True):
        self.w_grid = w_grid
        self.w = None
        self.standardize = standardize

    def _dists(self, H, G):
        bc = np.sqrt(H) @ np.sqrt(self.PH).T
        db = np.sqrt(np.clip(1 - bc, 0, None))
        de = cdist((G - self.mu) / self.sd, self.PG)
        return db, de

    def distances(self, H, G, w=None):
        w = self.w if w is None else w
        db, de = self._dists(H, G)
        return w * db + (1 - w) * de

    def predict(self, H, G, w=None):
        return self.classes[self.distances(H, G, w).argmin(1)]


def feat_svm(H, G, sqrt_h=True):
    return np.hstack([np.sqrt(H) if sqrt_h else H, G])


def load_model_a(path):
    import joblib
    # Saat di-pickle di notebook, class tercatat sebagai __main__.PrototypeClassifier.
    main = sys.modules['__main__']
    if not hasattr(main, 'PrototypeClassifier'):
        main.PrototypeClassifier = PrototypeClassifier
    bundle = joblib.load(path)
    proto = bundle['proto']
    if isinstance(proto, dict):                     # format alternatif: atribut disimpan sebagai dict
        p = PrototypeClassifier()
        p.__dict__.update(proto)
        bundle['proto'] = p
    bundle.setdefault('classes', DEFAULT_CLASSES)
    return bundle


def predict_model_a(bundle, feats, top=3):
    classes = list(bundle['classes'])
    H, G = feats['H'][None], feats['G'][None]
    out = {}

    t0 = time.perf_counter()
    proto = bundle['proto']
    d = proto.distances(H, G)[0]
    order = np.argsort(d)[:top]
    out['S1'] = {'ranking': [(classes[int(proto.classes[i])], float(d[i])) for i in order],
                 'score_name': 'jarak (makin kecil makin mirip)', 'w': proto.w,
                 'time': time.perf_counter() - t0}

    t0 = time.perf_counter()
    svm, sc = bundle['svm'], bundle['scaler']
    X = sc.transform(feat_svm(H, G))
    pred = int(svm.predict(X)[0])
    ranking = [(classes[pred], None)]
    try:
        dec = np.asarray(svm.decision_function(X))[0]
        if dec.ndim == 1 and dec.shape[0] == len(svm.classes_):
            order = np.argsort(-dec)[:top]
            ranking = [(classes[int(svm.classes_[i])], float(dec[i])) for i in order]
            if ranking[0][0] != classes[pred]:      # jaga konsistensi dengan predict() (voting OvO)
                ranking = [(classes[pred], None)] + [r for r in ranking if r[0] != classes[pred]][:top - 1]
    except Exception:
        pass
    out['S2'] = {'ranking': ranking, 'score_name': 'skor keputusan SVM (makin besar makin yakin)',
                 'time': time.perf_counter() - t0}
    return out


# ---------------------------------------------------------------- Model B
def load_model_b(path):
    import tensorflow as tf
    return tf.keras.models.load_model(path, compile=False)


def predict_model_b(model, img_rgb, classes=None, top=3):
    """Input sama dengan saat training: RGB, float 0-255, resize bilinear 224.
    preprocess_input MobileNetV2 sudah ada di dalam model, jadi tidak dinormalisasi lagi."""
    import tensorflow as tf
    classes = list(classes or DEFAULT_CLASSES)
    t0 = time.perf_counter()
    x = tf.image.resize(tf.convert_to_tensor(img_rgb), (IMG_SIZE, IMG_SIZE))[None]
    prob = model(x, training=False).numpy()[0]
    order = np.argsort(-prob)[:top]
    return {'ranking': [(classes[i], float(prob[i])) for i in order],
            'score_name': 'probabilitas softmax', 'time': time.perf_counter() - t0}


# ---------------------------------------------------------------- utilitas visual
def kmeans_label_image(lbl, bg_id):
    """Peta klaster K-means berwarna; klaster latar ditampilkan abu-abu gelap."""
    palette = np.array([[230, 159, 0], [86, 180, 233], [0, 158, 115], [240, 228, 66], [204, 121, 167]], np.uint8)
    out = palette[lbl % len(palette)].copy()
    out[lbl == bg_id] = (60, 60, 60)
    return out


def overlay_mask(img_bgr, mask):
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    dim = (rgb * 0.25).astype(np.uint8)
    out = np.where(mask[..., None] > 0, rgb, dim)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 64, 64), 2)
    return out


MODEL_DIR = Path(__file__).parent / 'models'
