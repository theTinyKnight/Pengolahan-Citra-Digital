"""Demo klasifikasi makanan Indonesia: Model A (PCD klasik) vs Model B (MobileNetV2).

Jalankan:  streamlit run app.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import pipeline as P

ROOT = Path(__file__).parent
MODEL_A_PATH = ROOT / 'models' / 'model_a.joblib'
MODEL_B_PATH = ROOT / 'models' / 'model_b_mobilenetv2.keras'
SAMPLE_DIR = ROOT / 'samples'
RESULT_DIR = ROOT / 'results'
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.webp')

st.set_page_config(page_title='Klasifikasi Makanan Indonesia', layout='wide')


# ---------------------------------------------------------------- pemuatan model (sekali saja)
@st.cache_resource(show_spinner='Memuat Model A...')
def get_model_a():
    return P.load_model_a(MODEL_A_PATH)


@st.cache_resource(show_spinner='Memuat Model B (TensorFlow)...')
def get_model_b():
    return P.load_model_b(MODEL_B_PATH)


def try_load(loader, path):
    if not path.exists():
        return None, f'File `{path.relative_to(ROOT).as_posix()}` belum ada.'
    try:
        return loader(), None
    except Exception as e:  # versi library berbeda, file rusak, dll.
        return None, f'Gagal memuat: {type(e).__name__}: {e}'


model_a, err_a = try_load(get_model_a, MODEL_A_PATH)
model_b, err_b = try_load(get_model_b, MODEL_B_PATH)
classes = list(model_a['classes']) if model_a else P.DEFAULT_CLASSES


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header('Model')
    st.markdown(('✅' if model_a else '⚠️') + ' **Model A** (segmentasi + HSV + GLCM)')
    if err_a:
        st.caption(err_a)
    st.markdown(('✅' if model_b else '⚠️') + ' **Model B** (MobileNetV2 fine-tuning)')
    if err_b:
        st.caption(err_b)
    if not (model_a and model_b):
        st.info('Salin `model_a.joblib` dan `model_b_mobilenetv2.keras` hasil sel terakhir notebook '
                'ke folder `models/`, lalu muat ulang halaman. Tahapan segmentasi tetap bisa dicoba tanpa model.')

    st.header('Pengaturan')
    run_s1 = st.checkbox('Model A, Skenario 1 (prototipe)', value=True, disabled=model_a is None)
    run_s2 = st.checkbox('Model A, Skenario 2 (SVM)', value=True, disabled=model_a is None)
    run_b = st.checkbox('Model B (MobileNetV2)', value=True, disabled=model_b is None)
    seg_method = st.radio('Metode segmentasi (tampilan tahapan)', ['kmeans_grabcut', 'otsu'],
                          format_func={'kmeans_grabcut': 'K-means Lab + GrabCut (usulan)',
                                       'otsu': 'Otsu saturasi (pembanding)'}.get)
    st.caption('Prediksi Model A selalu memakai K-means + GrabCut, sama seperti saat training. '
               'Pilihan Otsu hanya untuk membandingkan hasil segmentasi.')


# ---------------------------------------------------------------- input gambar
st.title('Klasifikasi Makanan Indonesia')
st.caption('10 kelas: ' + ', '.join(classes))

src = st.radio('Sumber gambar', ['Unggah', 'Kamera', 'Contoh'], horizontal=True)
pil = None
if src == 'Unggah':
    f = st.file_uploader('Pilih gambar makanan', type=['jpg', 'jpeg', 'png', 'webp', 'bmp'])
    if f:
        pil = Image.open(f)
elif src == 'Kamera':
    f = st.camera_input('Ambil foto')
    if f:
        pil = Image.open(f)
else:
    samples = sorted(p for p in SAMPLE_DIR.rglob('*') if p.suffix.lower() in IMG_EXTS) if SAMPLE_DIR.exists() else []
    if not samples:
        st.info('Folder `samples/` masih kosong. Isi dengan beberapa gambar dari data test '
                '(mis. `samples/Rendang/1.jpg`) agar demo tidak bergantung pada internet.')
    else:
        pick = st.selectbox('Pilih contoh', samples, format_func=lambda p: p.relative_to(SAMPLE_DIR).as_posix())
        pil = Image.open(pick)

if pil is None:
    st.stop()

pil = ImageOps.exif_transpose(pil).convert('RGB')     # foto HP: putar sesuai orientasi EXIF
img_rgb = np.asarray(pil)
img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)    # Model A dilatih dengan citra BGR (OpenCV)

with st.spinner('Segmentasi dan ekstraksi fitur...'):
    feats = P.extract_from_array(img_bgr)              # untuk Model A (selalu metode usulan)
    view = feats if seg_method == 'kmeans_grabcut' else P.extract_from_array(img_bgr, seg_method='otsu')

tab_pred, tab_steps, tab_eval = st.tabs(['Prediksi', 'Tahapan pengolahan citra', 'Hasil evaluasi'])


# ---------------------------------------------------------------- tab prediksi
def show_result(title, res, fmt):
    st.subheader(title)
    label = res['ranking'][0][0]
    st.markdown(f'### {label}')
    rows = [{'Peringkat': i + 1, 'Kelas': c, 'Nilai': ('–' if s is None else fmt(s))}
            for i, (c, s) in enumerate(res['ranking'])]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Nilai = {res['score_name']} · waktu klasifikasi {res['time'] * 1000:.0f} ms")


with tab_pred:
    left, right = st.columns([1, 2])
    with left:
        st.image(img_rgb, caption='Citra masukan', use_container_width=True)
        st.image(P.overlay_mask(feats['img'], feats['mask']), caption='Area makanan hasil segmentasi',
                 use_container_width=True)
    with right:
        cols = st.columns(3)
        if model_a and (run_s1 or run_s2):
            res_a = P.predict_model_a(model_a, feats)
            if run_s1:
                with cols[0]:
                    show_result(f"Model A · S1 (w={res_a['S1']['w']})", res_a['S1'], lambda v: f'{v:.4f}')
            if run_s2:
                with cols[1]:
                    show_result('Model A · S2 (SVM)', res_a['S2'], lambda v: f'{v:.3f}')
        if model_b and run_b:
            with cols[2]:
                with st.spinner('Model B...'):
                    res_b = P.predict_model_b(model_b, img_rgb, classes)
                show_result('Model B · MobileNetV2', res_b, lambda v: f'{v * 100:.1f}%')
        if not (model_a or model_b):
            st.warning('Belum ada model yang dimuat. Lihat petunjuk di sidebar. '
                       'Tab "Tahapan pengolahan citra" tetap bisa dicoba.')


# ---------------------------------------------------------------- tab tahapan
with tab_steps:
    s = view['steps']
    st.markdown('**1. Praproses**: resize 224×224 (INTER_AREA), lalu Gaussian blur 5×5')
    c1, c2 = st.columns(2)
    c1.image(cv2.resize(img_rgb, (P.IMG_SIZE, P.IMG_SIZE), interpolation=cv2.INTER_AREA),
             caption='Setelah resize', use_container_width=True)
    c2.image(cv2.cvtColor(view['img'], cv2.COLOR_BGR2RGB), caption='Setelah Gaussian blur', use_container_width=True)

    st.markdown('**2. Segmentasi**')
    if seg_method == 'kmeans_grabcut':
        c = st.columns(4)
        if 'kmeans_labels' in s:
            c[0].image(P.kmeans_label_image(s['kmeans_labels'], s['bg_id']),
                       caption='K-means Lab (K=3), abu-abu = klaster latar', use_container_width=True)
            c[1].image(s['kmeans_fg'] * 255, caption='Kandidat objek dari K-means', use_container_width=True)
        if 'grabcut' in s:
            c[2].image(s['grabcut'] * 255, caption='Setelah GrabCut', use_container_width=True)
        c[3].image(view['mask'], caption='Mask akhir (morfologi + isi lubang)', use_container_width=True)
    else:
        c = st.columns(2)
        c[0].image(view['mask'], caption='Otsu saturasi + opening/closing', use_container_width=True)
        c[1].image(P.overlay_mask(view['img'], view['mask']), caption='Overlay', use_container_width=True)
    if s.get('fallback'):
        st.warning(s['fallback'])
    st.caption(f"Area makanan: {view['mask'].mean() / 255 * 100:.1f}% dari citra")

    st.markdown('**3. Ekstraksi fitur**')
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('Tekstur GLCM (rata-rata 4 arah, jarak 1, 32 level, hanya area makanan)')
        st.dataframe(pd.DataFrame({'Fitur': P.GLCM_PROPS, 'Nilai': np.round(view['G'], 4)}),
                     hide_index=True, use_container_width=True)
    with c2:
        H = view['H']
        top = np.argsort(-H)[:8]
        hb, sb, vb = np.unravel_index(top, P.H_BINS)
        st.markdown('Histogram warna HSV 8×8×8 = 512 bin. Berikut 8 bin dengan proporsi terbesar:')
        swatch = [cv2.cvtColor(np.uint8([[[h * 22.5 + 11, s_ * 32 + 16, v * 32 + 16]]]), cv2.COLOR_HSV2RGB)[0, 0]
                  for h, s_, v in zip(hb, sb, vb)]
        st.dataframe(pd.DataFrame({
            'Warna': ['#%02x%02x%02x' % tuple(int(x) for x in c) for c in swatch],
            'Bin (H,S,V)': [f'({a},{b},{c})' for a, b, c in zip(hb, sb, vb)],
            'Proporsi': [f'{H[i] * 100:.1f}%' for i in top]}),
            hide_index=True, use_container_width=True)
        st.image(np.repeat(np.repeat(np.array(swatch, np.uint8)[None], 40, 0), 40, 1),
                 caption='Warna dominan (urut kiri ke kanan)')


# ---------------------------------------------------------------- tab evaluasi
with tab_eval:
    csv = RESULT_DIR / 'hasil_perbandingan.csv'
    if csv.exists():
        st.markdown('Hasil pada data uji (497 citra), dari notebook:')
        st.dataframe(pd.read_csv(csv), hide_index=True, use_container_width=True)
    for name, cap in [('confusion_matrix.png', 'Confusion matrix'), ]:
        if (RESULT_DIR / name).exists():
            st.image(str(RESULT_DIR / name), caption=cap)
    for name in ['metrik_per_kelas.csv', 'perbandingan_normalisasi.csv', 'selisih_normalisasi.csv']:
        if (RESULT_DIR / name).exists():
            with st.expander(name):
                st.dataframe(pd.read_csv(RESULT_DIR / name), hide_index=True, use_container_width=True)
