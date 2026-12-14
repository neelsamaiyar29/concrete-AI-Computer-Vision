"""ConcreteGuard AI Streamlit application."""
from pathlib import Path
import io
import json
import time
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="ConcreteGuard AI", page_icon="🏗️", layout="wide")
st.markdown("""<style>
.stApp {background: #f4f7f8; color:#142d38} [data-testid="stSidebar"] {background:#102f3a}
[data-testid="stSidebar"] * {color:#eff7f7} .block-container {padding-top:2rem}
.hero {padding:1.6rem 2rem;background:linear-gradient(120deg,#123b48,#176e70);color:white;border-radius:16px;margin-bottom:1rem}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>ConcreteGuard AI</h1><p>Intelligent concrete crack inspection · Preliminary image screening</p></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Navigation", ["Overview", "Image Inspection", "Model Training", "Evaluation & Analytics", "Dataset Explorer", "Project Information"])
model_path = ROOT / "models/best_model.keras"
threshold = st.sidebar.slider("Crack decision threshold", 0.05, 0.95, 0.50, 0.01, help="Lower thresholds tend to identify more cracks and may increase false alarms.")

def dataset_status():
    try:
        from src.data_loader import inspect_dataset
        return inspect_dataset(ROOT / "data" / "train")
    except Exception as exc:
        return {"error": str(exc)}

if page == "Overview":
    st.subheader("Screen concrete imagery with a transparent workflow")
    st.write("ConcreteGuard uses a MobileNetV2 transfer-learning classifier to flag images that may contain surface cracks. Results support preliminary inspection and do not certify structural condition.")
    a,b,c = st.columns(3)
    a.metric("Model", "Trained" if model_path.exists() else "Not trained")
    a2=dataset_status(); b.metric("Training images", a2.get("total", "Unavailable"))
    evaluation = ROOT / "results/evaluation.json"
    if evaluation.exists():
        result=json.loads(evaluation.read_text()); c.metric("Test recall", f"{result['recall']:.3f}")
        st.caption("Values shown are from the saved test evaluation.")
    else: c.metric("Test evaluation", "Unavailable")
    st.markdown("**Workflow:** validate labeled folders → split data → train and checkpoint → evaluate once on the test set → inspect images with probability and Grad-CAM.")
elif page == "Image Inspection":
    st.subheader("Inspect one or more images")
    uploads=st.file_uploader("Upload concrete images", type=["jpg","jpeg","png"], accept_multiple_files=True)
    if uploads:
        if not model_path.exists(): st.warning("No trained model is available. Configure the dataset and train first.")
        else:
            from src.predict import load_model, predict_image, gradcam
            model=load_model(model_path)
            rows=[]
            for uploaded in uploads:
                try:
                    image=Image.open(uploaded).convert("RGB")
                    prediction=predict_image(model, image, threshold)
                    rows.append({"Filename":uploaded.name,"Prediction":prediction["class"],"Crack probability":prediction["crack_probability"],"Threshold":threshold,"Latency (ms)":prediction["latency_ms"]})
                    with st.expander(f"{uploaded.name}: {prediction['class']} ({prediction['crack_probability']:.1%})", expanded=len(uploads)==1):
                        left,right=st.columns(2); left.image(image,caption="Uploaded image",use_container_width=True)
                        try:
                            import numpy as np
                            import cv2
                            heat=gradcam(model,image)
                            heat=cv2.resize(heat,(image.width,image.height))
                            color=cv2.applyColorMap(np.uint8(255*heat),cv2.COLORMAP_JET)[:,:,::-1]
                            overlay=np.uint8(.55*np.asarray(image)+.45*color)
                            right.image(overlay,caption="Grad-CAM overlay (approximate influence)",use_container_width=True)
                            st.caption("Warm regions contributed more to this model output. Grad-CAM is approximate and does not verify a real crack.")
                        except Exception as exc: right.info(f"Grad-CAM unavailable: {exc}")
                        from src.report_generator import report_html
                        report=report_html(uploaded.name,prediction)
                        st.download_button("Download preliminary screening report",report.encode(),f"{Path(uploaded.name).stem}_screening_report.html","text/html",key=f"report-{uploaded.name}-{len(rows)}")
                except Exception as exc: st.error(f"{uploaded.name}: {exc}")
            if rows:
                frame=pd.DataFrame(rows); st.dataframe(frame,use_container_width=True)
                st.download_button("Export predictions as CSV",frame.to_csv(index=False).encode(),"concreteguard_predictions.csv","text/csv")
    st.warning("AI screening only. This is not a structural safety certification; arrange qualified follow-up inspection where warranted.")
elif page == "Model Training":
    st.subheader("Train MobileNetV2")
    st.write("This runs a local training process in the Streamlit session. Keep the page open. Training metrics are written from real Keras callbacks.")
    data_root=ROOT/"data"
    ready=all((data_root/split/cls).is_dir() for split in ("train","val") for cls in ("no_crack","crack"))
    if not ready: st.info("Dataset not ready. Expected data/{train,val}/{no_crack,crack}/. See Dataset Explorer and data/README.md.")
    with st.form("training_config"):
        epochs=st.number_input("Head training epochs",1,100,15); batch=st.selectbox("Batch size",[16,32,64],index=1)
        fine=st.number_input("Fine-tuning epochs (optional)",0,50,0); go=st.form_submit_button("Start training",disabled=not ready)
    if go:
        try:
            from src.train import train
            progress=st.progress(0.0, text="Preparing training data")
            metric_area=st.empty()
            def update_epoch(epoch, logs, learning_rate):
                total=int(epochs)+int(fine)
                progress.progress(min(epoch/total,1.0),text=f"Epoch {epoch} of up to {total}")
                metric_area.json({"epoch":epoch,"train_accuracy":logs.get("accuracy"),"validation_accuracy":logs.get("val_accuracy"),"train_loss":logs.get("loss"),"validation_loss":logs.get("val_loss"),"precision":logs.get("precision"),"recall":logs.get("recall"),"learning_rate":float(learning_rate)})
            with st.spinner("Training... check the terminal for epoch logs."):
                hist=train(dataset_dir=str(data_root),epochs=int(epochs),batch_size=int(batch),fine_tune_epochs=int(fine),progress_callback=update_epoch)
            st.success("Training completed; best validation-loss checkpoint saved.")
            st.line_chart(pd.DataFrame({k:v for k,v in hist.items() if k in ("accuracy","val_accuracy","loss","val_loss")}))
        except Exception as exc: st.error(f"Training did not complete: {exc}")
    history=ROOT/"logs/training_history.csv"
    if history.exists(): st.dataframe(pd.read_csv(history).tail(10),use_container_width=True)
elif page == "Evaluation & Analytics":
    st.subheader("Held-out test evaluation")
    evaluation=ROOT/"results/evaluation.json"
    if evaluation.exists():
        result=json.loads(evaluation.read_text()); cols=st.columns(5)
        for col,key in zip(cols,["accuracy","precision","recall","specificity","f1"]): col.metric(key.replace("_"," ").title(),f"{result[key]:.3f}")
        st.error(f"False negatives: {result['fn']} · Missed cracks matter for screening. Review them carefully.")
        if "per_class" in result: st.dataframe(pd.DataFrame(result["per_class"]).T, use_container_width=True)
        for name in ["confusion_matrix.png","roc_curve.png","precision_recall_curve.png"]:
            if (ROOT/"results"/name).exists(): st.image(str(ROOT/"results"/name),caption=name.replace("_"," ").replace(".png",""))
        st.json(result)
    else: st.info("Evaluation unavailable. Train a model and run: python -m src.evaluate")
    if st.button("Evaluate on test split",disabled=not model_path.exists()):
        try:
            from src.evaluate import evaluate
            result=evaluate(str(ROOT/"data"),str(model_path),threshold)
            st.success("Test evaluation saved."); st.json(result)
        except Exception as exc: st.error(f"Evaluation failed: {exc}")
elif page == "Dataset Explorer":
    st.subheader("Dataset integrity and class balance")
    st.write("Source-level grouping is unavailable for the standard patch dataset. The preparation utility keeps byte-identical images together across splits; near-duplicate patch leakage remains a dataset limitation.")
    try:
        from src.data_loader import inspect_dataset
        root=ROOT/"data/raw"
        report=inspect_dataset(root)
        st.json({k:v for k,v in report.items() if k!="duplicates"})
        if report["duplicates"]: st.warning(f"Exact duplicate groups: {len(report['duplicates'])}")
        for label in ("no_crack","crack"):
            files=list((root/label).glob("*"))[:5]
            if files:
                st.markdown(f"**{label} samples**")
                st.image([str(p) for p in files],width=150)
    except Exception as exc: st.info(str(exc))
    st.markdown("Put the downloaded dataset in `data/raw/{no_crack,crack}` then run `python -m src.prepare_data`.")
elif page == "Project Information":
    st.subheader("Method and responsible use")
    st.markdown("""**Architecture:** RGB 224×224 image → training-only augmentation → frozen ImageNet MobileNetV2 → global average pooling → dropout → sigmoid crack probability. MobileNetV2 inputs are mapped to [-1, 1].

**Loss:** Binary cross-entropy is `−[y log(p) + (1−y) log(1−p)]`, averaged across examples. Adam adapts parameter updates using moving averages of gradients and squared gradients. Dropout and early stopping help limit overfitting.

**Limitations:** Patch-level images do not represent every field condition. Dataset patches may be correlated, image resolution and lighting affect visibility, and Grad-CAM is an approximate attribution. Probability is not crack width, depth, severity, or structural risk. Obtain qualified engineering inspection for decisions.""")
    st.markdown("Dataset: [Mendeley Concrete Crack Images for Classification](https://data.mendeley.com/datasets/5y9wdsg2zt/2). Framework: [TensorFlow](https://www.tensorflow.org/), [Streamlit](https://docs.streamlit.io/). Study notes: [Viva preparation](STUDY_GUIDE.md).")
