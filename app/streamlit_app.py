"""FishMeasure demo app: upload a catch photo, get species, lengths and weights.

Run:  streamlit run app/streamlit_app.py
Needs trained weights (models/fish_seg.pt, models/species_cls.pt) and `pip install -e ".[train,app]"`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from fishmeasure.calibration import Calibration, MarkerBoard
from fishmeasure.fisheries import catch_summary, load_species_params
from fishmeasure.pipeline import FishMeasurePipeline, board_provider, chain_providers, fixed_provider
from fishmeasure.viz import draw_results

st.set_page_config(page_title="FishMeasure", page_icon=None, layout="wide")
st.title("FishMeasure")
st.caption("Species and total length of every fish in a catch photo. Put the printed measuring board in the frame.")

with st.sidebar:
    st.header("Models")
    seg_w = st.text_input("Segmenter weights", "models/fish_seg.pt")
    cls_w = st.text_input("Species classifier weights (optional)", "models/species_cls.pt")
    names_yaml = st.text_input("Classifier species list", "data/crops/crops_summary.yaml")
    conf = st.slider("Detection confidence", 0.05, 0.9, 0.25, 0.05)
    st.header("Scale")
    board_choice = st.selectbox("Measuring board", ["a3", "a4", "large", "xl", "none"], index=0)
    px_per_cm = st.number_input("Fallback pixels per cm (0 = none)", min_value=0.0, value=0.0, step=0.5)
    species_cfg = st.text_input("Species parameters", "configs/species.yaml")


@st.cache_resource(show_spinner="Loading models...")
def load_pipeline(seg_w: str, cls_w: str, names_yaml: str, conf: float, species_cfg: str) -> FishMeasurePipeline:
    from fishmeasure.models import YoloClassifier, YoloSegmenter

    seg = YoloSegmenter(seg_w, conf=conf)
    cls = None
    if cls_w and Path(cls_w).exists():
        names = yaml.safe_load(Path(names_yaml).read_text()).get("species") if Path(names_yaml).exists() else None
        cls = YoloClassifier(cls_w, species_names=names)
    params = load_species_params(species_cfg) if Path(species_cfg).exists() else {}
    return FishMeasurePipeline(seg, cls, species_params=params)


up = st.file_uploader("Catch photo", type=["jpg", "jpeg", "png"])
if up is None:
    st.info("Upload a photo to start. Print a board with `fishmeasure make-board --preset a3`.")
    st.stop()
if not Path(seg_w).exists():
    st.error(f"Segmenter weights not found at {seg_w}. Train them with the Colab notebook first.")
    st.stop()

image = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
pipe = load_pipeline(seg_w, cls_w, names_yaml, conf, species_cfg)
providers = []
if board_choice != "none":
    providers.append(board_provider(MarkerBoard.preset(board_choice)))
if px_per_cm > 0:
    providers.append(fixed_provider(Calibration.from_scale(px_per_cm)))
pipe.calibration = chain_providers(*providers) if providers else None

with st.spinner("Measuring..."):
    results, cal = pipe.run(image)

left, right = st.columns([3, 2])
with left:
    st.image(cv2.cvtColor(draw_results(image, results, cal), cv2.COLOR_BGR2RGB), use_container_width=True)
with right:
    if cal is None:
        st.warning("No measuring board found and no fallback scale: lengths are in pixels.")
    else:
        st.success(f"Calibration: {cal.source} (plane RMS {0 if cal.rms_cm is None else cal.rms_cm:.2f} cm)")
    df = pd.DataFrame([r.row() for r in results])
    if len(df):
        show = df[["index", "species", "species_conf", "length_cm", "weight_g", "score", "flags"]]
        st.dataframe(show.round(2), use_container_width=True, hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False), file_name=f"{Path(up.name).stem}_fish.csv")
        if cal is not None and pipe.species_params:
            st.subheader("Catch summary")
            st.dataframe(catch_summary(df, pipe.species_params).round(2), hide_index=True)
    else:
        st.write("No fish found.")
