import streamlit as st

from plant_disease.config import CLASSES, PROD, RES, read
from plant_disease.inference.validation import validate_image
from plant_disease.models.artifacts import load_model
from plant_disease.services.prediction_service import PredictionService

st.set_page_config(
    page_title="Leaf Check · PlantVillage", page_icon="🌿", layout="wide"
)


@st.cache_resource
def service(version):
    return PredictionService(*load_model())


def clear():
    st.session_state.pop("result", None)


def guidance(item):
    st.markdown("#### What to look for")
    st.write(item["symptoms"])
    st.markdown("#### Next steps")
    st.write(item["action"], item["prevention"])
    st.link_button("Open plant health reference", item["source"])


def analyze(engine):
    st.header("Check a leaf")
    st.write(
        "Photograph one leaf in even light. Keep its edges visible and the background simple."
    )
    if engine is None:
        st.info(
            "Predictions are unavailable until a verified 38-class model is installed. You can still browse the crop library."
        )
    left, right = st.columns([1, 1], gap="large")
    with left:
        file = st.file_uploader(
            "Leaf photograph",
            type=["jpg", "jpeg", "png"],
            key="image_" + str(st.session_state.get("generation", 0)),
            on_change=clear,
            disabled=engine is None,
        )
        if file is None:
            return
        raw = file.getvalue()
        try:
            img = validate_image(raw)
        except ValueError as exc:
            st.error(str(exc))
            return
        img.thumbnail((800, 800))
        st.image(img, caption="Your photograph")
        cam = st.checkbox("Show model attention", True, on_change=clear)
        if st.button("Analyze leaf", type="primary", width="stretch"):
            clear()
            try:
                with st.spinner("Analyzing leaf…"):
                    st.session_state.result = engine.analyze_leaf(raw, cam)
            except (RuntimeError, ValueError):
                st.error("Analysis failed. Try a different image.")
        if st.button("Reset"):
            clear()
            st.session_state.generation = st.session_state.get("generation", 0) + 1
            st.rerun()
    with right:
        result = st.session_state.get("result")
        if result is None:
            return
        if result.is_uncertain:
            st.warning("Uncertain result. Try a clearer photograph before acting.")
        else:
            st.subheader(f"{result.crop} · {result.condition}")
        st.caption("Top three model scores")
        for key, score in result.top_predictions:
            label = CLASSES[key]
            st.progress(
                score, text=f"{label['crop']} · {label['condition']}   {score:.1%}"
            )
        if result.heatmap is not None:
            st.image(
                result.heatmap,
                caption="Highlighted areas influenced the model. They do not identify disease boundaries.",
            )
        elif cam and not result.is_uncertain:
            st.caption("Attention overlay unavailable.")
        if result.recommendation:
            guidance(result.recommendation)
        st.caption(f"{result.model_version} · {result.inference_time_ms:.0f} ms")


def main(preview=None):
    st.title("Leaf Check")
    st.caption("PLANTVILLAGE   /   14 crops   /   38 leaf conditions")
    engine = preview
    if preview is not None:
        st.warning(
            "Local training preview · This checkpoint has not passed independent testing."
        )
    elif (PROD / "checksums.json").exists():
        try:
            engine = service((PROD / "checksums.json").read_text())
        except (OSError, ValueError, RuntimeError, KeyError):
            st.error("Model verification failed. Predictions are disabled.")
    page = st.radio(
        "Section",
        ["Analyze", "Crop library", "Performance", "About"],
        horizontal=True,
        label_visibility="collapsed",
    )
    st.divider()
    if page == "Analyze":
        analyze(engine)
    elif page == "Crop library":
        crop = st.selectbox("Crop", sorted({v["crop"] for v in CLASSES.values()}))
        guides = read(RES / "recommendations.json")
        for k, v in CLASSES.items():
            if v["crop"] == crop:
                with st.expander(v["condition"]):
                    guidance(guides[k])
    elif page == "Performance":
        if engine is None or preview is not None:
            st.info("Independent test results will appear after model verification.")
        else:
            import pandas as pd

            metrics = read(PROD / "metrics.json")
            st.subheader(engine.meta["architecture"])
            for col, k in zip(st.columns(3), ["accuracy", "macro_f1", "min_recall"]):
                col.metric(k.replace("_", " ").title(), f"{metrics[k]:.2%}")
            if "comparison" in metrics:
                st.subheader("Validation comparison")
                st.dataframe(
                    pd.DataFrame(metrics["comparison"]).set_index("architecture")
                )
                history = pd.DataFrame(metrics["history"]).set_index("epoch")
                st.line_chart(history[["accuracy", "val_accuracy", "macro_f1"]])
                st.caption(
                    "Training accuracy, validation accuracy and validation macro F1 by epoch."
                )
                st.subheader("Independent test performance")
                st.dataframe(pd.DataFrame(metrics["per_class"]).T.sort_values("recall"))
            st.write(
                "Test confusion matrix · rows are actual labels and columns are predictions."
            )
            st.dataframe(
                pd.DataFrame(
                    metrics["matrix"], index=list(CLASSES), columns=list(CLASSES)
                )
            )
    else:
        st.subheader("How it works")
        st.write(
            "A PyTorch image classifier compares your photo with patterns learned from PlantVillage leaf photographs. The optional Grad-CAM overlay shows regions that influenced its score."
        )
        st.markdown(
            "[PlantVillage dataset](https://huggingface.co/datasets/mohanty/PlantVillage) · Mohanty et al. · CC BY-SA 3.0"
        )
        st.write(
            "The app processes photos on the server in session memory. It does not save a prediction history. Reset clears the current result."
        )
    st.divider()
    st.caption(
        "Field photos and unsupported crops may receive confident errors. Confirm suspected disease with a local plant specialist before treatment."
    )


if __name__ == "__main__":
    main()
