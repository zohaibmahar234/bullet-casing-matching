"""
Streamlit demo for Streamlit Community Cloud. Upload two X3P scan files;
estimates whether they were fired from the same gun.

Needs `siamese.pt` (from `python src/train.py --data_root ... --out
siamese.pt`) committed to this repo, next to this file. See README's
"Deploy" section.
"""
import os
import sys
import tempfile

import streamlit as st
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from baseline import best_rotation_correlation  # noqa: E402
from clean import prepare  # noqa: E402
from model import build_embedder, pair_distance  # noqa: E402
from x3p import read_x3p  # noqa: E402

MODEL_PATH = "siamese.pt"

st.set_page_config(page_title="Match a Bullet Casing to the Gun That Fired It")
st.title("Match a Bullet Casing to the Gun That Fired It")
st.write(
    "A Siamese ResNet-18 trained with contrastive loss on NIST breech-face "
    "scans, alongside the classical rotation-correlation baseline. Upload two "
    "X3P scans and the approximate firing-pin dent location to compare them."
)


@st.cache_resource
def load_model():
    net = build_embedder(pretrained=False)
    loaded = False
    if os.path.exists(MODEL_PATH):
        net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=False))
        loaded = True
    net.eval()
    return net, loaded


net, model_loaded = load_model()
if not model_loaded:
    st.warning(
        "No trained siamese.pt found in this repo yet — train with src/train.py "
        "and commit siamese.pt next to this file."
    )

col1, col2 = st.columns(2)
scan_a_file = col1.file_uploader("Scan A (.x3p)", type=["x3p"])
scan_b_file = col2.file_uploader("Scan B (.x3p)", type=["x3p"])

pin_x = st.number_input("Firing pin center X (px)", value=64.0)
pin_y = st.number_input("Firing pin center Y (px)", value=64.0)
pin_r = st.number_input("Firing pin radius (px)", value=10.0)

if scan_a_file is not None and scan_b_file is not None and st.button("Compare scans"):
    with st.spinner("Cleaning scans and comparing..."):
        paths = []
        for f in (scan_a_file, scan_b_file):
            with tempfile.NamedTemporaryFile(suffix=".x3p", delete=False) as tmp:
                tmp.write(f.read())
                paths.append(tmp.name)

        raw_a, raw_b = read_x3p(paths[0]), read_x3p(paths[1])
        clean_a = prepare(raw_a, (pin_x, pin_y), pin_r, out_size=128)
        clean_b = prepare(raw_b, (pin_x, pin_y), pin_r, out_size=128)
        for p in paths:
            os.unlink(p)

        baseline_score, angle = best_rotation_correlation(clean_a, clean_b, angle_step=5.0)

        a_t = torch.from_numpy(clean_a).unsqueeze(0).unsqueeze(0).float()
        b_t = torch.from_numpy(clean_b).unsqueeze(0).unsqueeze(0).float()
        with torch.no_grad():
            dist = float(pair_distance(net, a_t, b_t).item())

    st.write(f"**Rotation-correlation baseline:** {baseline_score:.3f} at {angle:.0f}°")
    st.write(f"**Siamese network embedding distance:** {dist:.3f}  "
             f"(smaller = more likely the same gun)")
