# app.py - SKIN CANCER DETECTION WITH CNN INFERENCE (MobileNetV2, EfficientNetB3, ResNet50)
import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import io
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# ── Page Setup ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Cancer AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ──────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #ffffff; padding: 1rem; }
    div[data-testid="column"] { padding: 0 10px !important; }
    .stProgress > div > div > div > div { background-color: #FF4B4B !important; }

    div[data-testid="stMetric"] {
        background-color: #1E1E1E !important;
        padding: 20px 15px !important;
        border-radius: 12px !important;
        border: 1px solid #444 !important;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important;
        margin-bottom: 10px !important;
        min-height: 120px !important;
    }
    div[data-testid="stMetric"] label { color: #AAAAAA !important; font-size: 1rem !important; font-weight: 600 !important; }
    div[data-testid="stMetric"] div { color: #FFFFFF !important; font-size: 2.2rem !important; font-weight: 800 !important; line-height: 1.2 !important; }
    div[data-testid="stMetricValue"] { color: #FFFFFF !important; font-size: 2.2rem !important; font-weight: 800 !important; }
    div[data-testid="stMetricDelta"] { color: #4CAF50 !important; }

    .model-card {
        background-color: #1E1E1E !important;
        padding: 20px !important;
        border-radius: 12px !important;
        margin: 15px 0 !important;
        border-left: 6px solid;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important;
    }
    .model-card.high-risk  { border-left-color: #FF4444 !important; }
    .model-card.borderline { border-left-color: #FFA500 !important; }
    .model-card.low-risk   { border-left-color: #00C851 !important; }
    .model-card.cnn-card   { border-left-color: #7C3AED !important; }

    .model-detail-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-top: 15px; }
    .model-detail-label { color: #AAAAAA; }
    .model-detail-value { color: #FFFFFF; font-weight: 600; text-align: right; }

    .cnn-badge {
        display: inline-block;
        background: linear-gradient(90deg, #7C3AED, #4F46E5);
        color: white;
        font-size: 0.65rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 20px;
        margin-left: 8px;
        vertical-align: middle;
        letter-spacing: 0.05em;
    }

    .stDataFrame { background-color: #1E1E1E !important; border-radius: 8px !important; overflow: hidden !important; }
    .stDataFrame td { color: #FFFFFF !important; padding: 8px !important; }

    .streamlit-expanderHeader { background-color: #2D2D2D !important; color: #FFFFFF !important; border-radius: 8px !important; font-weight: 600 !important; }
    .streamlit-expanderContent { background-color: #2D2D2D !important; color: #FFFFFF !important; padding: 15px !important; border-radius: 0 0 8px 8px !important; }

    .stTabs [data-baseweb="tab-list"] { gap: 10px; background-color: #2D2D2D !important; padding: 10px !important; border-radius: 10px !important; }
    .stTabs [data-baseweb="tab"] { background-color: #3D3D3D !important; color: #FFFFFF !important; border-radius: 6px !important; padding: 8px 16px !important; font-weight: 600 !important; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { background-color: #FF4B4B !important; }

    .stButton button { background-color: #2D2D2D !important; color: #FFFFFF !important; border: 1px solid #444 !important; border-radius: 8px !important; padding: 8px 16px !important; font-weight: 600 !important; }
    .stButton button:hover { background-color: #3D3D3D !important; border-color: #666 !important; }
    .stDownloadButton button { background-color: #2D2D2D !important; color: #FFFFFF !important; border-radius: 8px !important; padding: 8px 16px !important; font-weight: 600 !important; }

    .stAlert { background-color: #2D2D2D !important; color: #FFFFFF !important; border-radius: 8px !important; border-left: 6px solid !important; padding: 16px !important; }
    .stCaption { color: #FFA500 !important; font-weight: 600 !important; }
    .stProgress { margin: 15px 0 !important; }
    h3 { margin: 25px 0 15px 0 !important; color: #333333 !important; }

    .stFileUploader { color: #FFFFFF !important; }
    .stFileUploader > div { color: #FFFFFF !important; background-color: #2D2D2D !important; border: 1px solid #444 !important; }
    .stFileUploader label { color: #FFFFFF !important; font-weight: 600 !important; font-size: 1rem !important; }
    .stFileUploader [data-testid="stFileUploaderDropzone"] { color: #FFFFFF !important; background-color: #1E1E1E !important; border: 2px dashed #3B82F6 !important; }
    .stFileUploader [data-testid="stFileUploaderDropzone"] span { color: #FFFFFF !important; }
    .stFileUploader button { background-color: #3B82F6 !important; color: #FFFFFF !important; border: 1px solid #2563EB !important; }

    .model-status-ok  { color: #00C851; font-weight: 600; }
    .model-status-err { color: #FF4444; font-weight: 600; }
    .model-status-cnn { color: #7C3AED; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ── CNN Model Registry ─────────────────────────────────────────────
# 'preprocess' controls normalization at inference time — MUST match
# what each model was actually trained with (see _preprocess_for_model).
CNN_MODEL_FILES = {
    'CNN (MobileNetV2)':    {'path': 'models/cnn_mobilenet.h5',      'preprocess': 'rescale'},
    'CNN (EfficientNetB3)': {'path': 'models/cnn_efficientnetb3.h5', 'preprocess': 'efficientnet'},
    'CNN (ResNet50)':       {'path': 'models/cnn_resnet50.h5',       'preprocess': 'rescale'},
}


# ── Load CNN Models (cached) ──────────────────────────────────────
@st.cache_resource
def load_cnn_models():
    """Load all available CNN models once at startup."""
    import tensorflow as tf
    loaded = {}
    for name, cfg in CNN_MODEL_FILES.items():
        if os.path.exists(cfg['path']):
            try:
                loaded[name] = tf.keras.models.load_model(cfg['path'])
            except Exception:
                loaded[name] = None
        else:
            loaded[name] = None
    return loaded


# ── Initialize ───────────────────────────────────────────────────
cnn_models = load_cnn_models()

# ── Title ────────────────────────────────────────────────────────
st.title("🔬 AI Skin Cancer Detection System")
st.write("Capture or upload skin lesion image for ABCD analysis")

# ── Session State ────────────────────────────────────────────────
for key in ['camera_image', 'uploaded_image', 'analysis_results']:
    if key not in st.session_state:
        st.session_state[key] = None

# ── ABCD Feature Extraction ──────────────────────────────────────
def extract_abcd_features(image):
    img_array = np.array(image)
    if len(img_array.shape) == 2:
        img_rgb = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif img_array.shape[2] == 4:
        img_rgb = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
    else:
        img_rgb = img_array

    gray    = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    height, width = blurred.shape

    left_half     = blurred[:, :width//2]
    right_half    = blurred[:, width//2:]
    right_flipped = cv2.flip(right_half, 1)
    min_h = min(left_half.shape[0], right_flipped.shape[0])
    min_w = min(left_half.shape[1], right_flipped.shape[1])
    if min_w > 0 and min_h > 0:
        l = cv2.resize(left_half[:min_h, :min_w], (100, 100))
        r = cv2.resize(right_flipped[:min_h, :min_w], (100, 100))
        asymmetry = np.mean(np.abs(l.astype(float) - r.astype(float))) / 255.0
    else:
        asymmetry = 0.2

    edges = cv2.Canny(blurred, 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour   = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        area      = cv2.contourArea(contour)
        if perimeter > 0 and area > 0:
            circularity = (4 * np.pi * area) / (perimeter * perimeter)
            border = max(0, min(1 - circularity, 0.9))
        else:
            border = 0.2
        x, y, w, h     = cv2.boundingRect(contour)
        diameter_pixels = max(w, h)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    else:
        border          = 0.2
        diameter_pixels = min(height, width) // 4
        mask            = np.ones_like(gray) * 255

    lesion_pixels = img_rgb[mask > 128]
    if len(lesion_pixels) > 10:
        lesion_hsv = cv2.cvtColor(lesion_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
        hue_std    = np.std(lesion_hsv[:, 0, 0]) / 180.0
        rgb_std    = np.mean(np.std(lesion_pixels, axis=0)) / 255.0
        color      = (hue_std + rgb_std) / 2
    else:
        color = 0.2

    diameter_mm = diameter_pixels / 15.0

    return {
        'Asymmetry': float(min(max(asymmetry,   0.1), 0.8)),
        'Border':    float(min(max(border,       0.1), 0.8)),
        'Color':     float(min(max(color,        0.1), 0.8)),
        'Diameter':  float(min(max(diameter_mm, 2.0), 20.0))
    }, edges, mask


def calculate_abcd_score(abcd_features):
    weights = {'Asymmetry': 0.4, 'Border': 0.3, 'Color': 0.2, 'Diameter': 0.1}
    score = 0
    for feature, value in abcd_features.items():
        if feature == 'Diameter':
            score += min(value / 15.0, 1.0) * weights[feature] * 100
        else:
            score += value * weights[feature] * 100
    return min(score, 100)


# ── Image Quality Check ───────────────────────────────────────────
def check_image_suitability(image):
    w, h     = image.size
    warnings = []
    aspect   = max(w, h) / min(w, h)
    if aspect > 1.8:
        warnings.append("Image is not square — please crop so the lesion fills most of the frame.")
    if w > 1500 and h > 1500:
        warnings.append("Image appears to be a full photo. Zoom in on the single lesion only for accurate results.")
    if w < 50 or h < 50:
        warnings.append("Image resolution is very low. Use a clearer, closer photo.")
    img_array   = np.array(image.convert('RGB'))
    cy, cx      = h // 2, w // 2
    crop        = img_array[cy//2: cy + cy//2, cx//2: cx + cx//2]
    if crop.size > 0:
        channel_std = np.std(crop.reshape(-1, 3), axis=0).mean()
        if channel_std > 72:
            warnings.append("Image appears complex (e.g. full face or background). "
                            "For best results, photograph a single isolated lesion.")
    return warnings


# ── CNN Preprocessing (architecture-specific) ─────────────────────
def _preprocess_for_model(image, preprocess_type):
    """Resize + normalize an image to match what each CNN was TRAINED on.

    IMPORTANT: this must mirror each model's training pipeline exactly:
    - MobileNetV2 and ResNet50 here were both trained with
      ImageDataGenerator(rescale=1./255) -> plain /255, range [0,1].
    - EfficientNetB3 was trained with efficientnet.preprocess_input
      (raw 0-255 in, normalized internally by the model's own layers).
    If you retrain any of these with different preprocessing, update
    the corresponding branch below to match — a mismatch here won't
    error, it will just silently produce wrong probabilities.
    """
    img = image.convert('RGB').resize((224, 224))
    arr = np.array(img).astype('float32')

    if preprocess_type == 'rescale':
        arr = arr / 255.0
    elif preprocess_type == 'efficientnet':
        from tensorflow.keras.applications.efficientnet import preprocess_input
        arr = preprocess_input(arr)
    else:
        raise ValueError(f"Unknown preprocess type: {preprocess_type}")

    return np.expand_dims(arr, axis=0)


# ── CNN Inference (multi-model) ────────────────────────────────────
def run_cnn_inference(image, selected_cnns):
    """Run inference across all selected CNN models."""
    results = []
    for name, cfg in CNN_MODEL_FILES.items():
        if not selected_cnns.get(name, False):
            continue

        model = cnn_models.get(name)
        if model is None:
            results.append({
                'Model': name,
                'Prediction': f"MODEL NOT LOADED — place {os.path.basename(cfg['path'])} in models/",
                'Confidence': 'N/A', 'Raw': -1,
                'MalignantProb': 50.0, 'error': True, 'is_cnn': True
            })
            continue

        try:
            cnn_input      = _preprocess_for_model(image, cfg['preprocess'])
            malignant_prob = float(model.predict(cnn_input, verbose=0)[0][0]) * 100
            confidence     = max(malignant_prob, 100 - malignant_prob)

            if malignant_prob >= 65:
                risk_label = 'HIGH RISK - Malignant'
            elif malignant_prob >= 40:
                risk_label = 'BORDERLINE - Suspicious'
            else:
                risk_label = 'LOW RISK - Benign'

            results.append({
                'Model':         name,
                'Prediction':    risk_label,
                'Confidence':    f"{confidence:.1f}%",
                'MalignantProb': malignant_prob,
                'Raw':           int(malignant_prob >= 50),
                'error':         False,
                'is_cnn':        True
            })
        except Exception as e:
            results.append({
                'Model': name,
                'Prediction': f'ERROR: {str(e)[:40]}',
                'Confidence': 'N/A', 'Raw': -1,
                'MalignantProb': 50.0, 'error': True, 'is_cnn': True
            })
    return results


# ── Full Analysis ─────────────────────────────────────────────────
def run_full_analysis(image, selected_cnns):
    abcd_features, edges, mask = extract_abcd_features(image)
    abcd_score = calculate_abcd_score(abcd_features)

    all_results = run_cnn_inference(image, selected_cnns)

    # Attach ABCD to every result
    for r in all_results:
        r['ABCD Score'] = f"{abcd_score:.1f}/100"
        r['Asymmetry']  = abcd_features['Asymmetry']
        r['Border']     = abcd_features['Border']
        r['Color']      = abcd_features['Color']
        r['Diameter']   = abcd_features['Diameter']

    valid_results    = [r for r in all_results if not r.get('error')]
    high_risk_count  = sum(1 for r in valid_results if 'HIGH RISK'  in r['Prediction'])
    borderline_count = sum(1 for r in valid_results if 'BORDERLINE' in r['Prediction'])
    total_models     = len(valid_results)

    return all_results, high_risk_count, borderline_count, total_models, abcd_features, abcd_score, edges, mask


# ── Sidebar ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("📷 Image Source")
    tab1, tab2 = st.tabs(["📸 Camera", "📁 Upload"])

    with tab1:
        st.subheader("Camera Capture")
        camera_image = st.camera_input(
            "Take a photo of the skin lesion",
            help="Ensure good lighting and clear focus on the lesion",
            key="camera_input"
        )
        if camera_image is not None:
            st.session_state.camera_image    = camera_image
            st.session_state.uploaded_image  = None
            st.session_state.analysis_results = None
            image = Image.open(camera_image)
            st.image(image, caption="Captured Image", use_container_width=True)
            st.caption(f"Captured: {datetime.now().strftime('%H:%M:%S')}")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 Retake", use_container_width=True, key="retake_camera"):
                    st.session_state.camera_image = None
                    st.rerun()
            with col2:
                if st.button("✅ Use This", use_container_width=True, key="use_camera"):
                    st.success("Image selected for analysis")
        elif st.session_state.camera_image is not None:
            st.info("Using captured image")
            image = Image.open(st.session_state.camera_image)
            st.image(image, caption="Previous Capture", use_container_width=True)
            if st.button("🔄 Capture New", use_container_width=True, key="capture_new"):
                st.session_state.camera_image = None
                st.rerun()

    with tab2:
        st.subheader("Upload Image")
        uploaded_file = st.file_uploader(
            "Choose skin lesion image",
            type=['jpg', 'png', 'jpeg', 'bmp'],
            help="Supported formats: JPG, PNG, JPEG, BMP",
            key="file_uploader"
        )
        if uploaded_file is not None:
            st.session_state.uploaded_image   = uploaded_file
            st.session_state.camera_image     = None
            st.session_state.analysis_results = None
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_container_width=True)
            st.caption(f"File: {uploaded_file.name}")
            st.caption(f"Size: {image.size[0]}×{image.size[1]} pixels")
            if st.button("🔄 Upload Different", use_container_width=True, key="upload_different"):
                st.session_state.uploaded_image = None
                st.rerun()
        elif st.session_state.uploaded_image is not None:
            st.info("Using uploaded image")
            image = Image.open(st.session_state.uploaded_image)
            st.image(image, caption="Previous Upload", use_container_width=True)
            if st.button("🔄 Upload New", use_container_width=True, key="upload_new"):
                st.session_state.uploaded_image = None
                st.rerun()

    st.markdown("---")
    st.header("🤖 Model Selection")
    use_cnn_mobilenet = st.checkbox(
        "🧠 MobileNetV2", True, key="use_cnn_mobilenet",
        help="Lightweight CNN — requires cnn_mobilenet.h5 in models/"
    )
    use_cnn_effnet = st.checkbox(
        "🧠 EfficientNetB3", True, key="use_cnn_effnet",
        help="Higher-capacity CNN — requires cnn_efficientnetb3.h5 in models/"
    )
    use_cnn_resnet = st.checkbox(
        "🧠 ResNet50", True, key="use_cnn_resnet",
        help="Classic literature-baseline CNN — requires cnn_resnet50.h5 in models/"
    )

    selected_cnns = {
        'CNN (MobileNetV2)':    use_cnn_mobilenet,
        'CNN (EfficientNetB3)': use_cnn_effnet,
        'CNN (ResNet50)':       use_cnn_resnet,
    }

    st.markdown("---")
    st.header("⚙️ Analysis Settings")
    show_abcd    = st.checkbox("Show ABCD Analysis", True, key="show_abcd")
    show_details = st.checkbox("Show Model Details",  True, key="show_details")

    st.markdown("---")
    st.header("📦 Model Status")
    for name, model in cnn_models.items():
        if model is not None:
            st.markdown(f"<span class='model-status-cnn'>🧠 {name} ✅</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"<span class='model-status-err'>🧠 {name} — not found</span>", unsafe_allow_html=True)
            path = CNN_MODEL_FILES[name]['path']
            if selected_cnns.get(name):
                st.caption(f"Train on Colab → download → place at {path}")

    st.markdown("---")
    st.caption("System Status: ✅ Ready")


# ── Main Content ──────────────────────────────────────────────────
current_image     = None
image_source_name = ""

if st.session_state.camera_image is not None:
    current_image     = Image.open(st.session_state.camera_image)
    image_source_name = "📸 Camera Capture"
elif st.session_state.uploaded_image is not None:
    current_image     = Image.open(st.session_state.uploaded_image)
    image_source_name = f"📁 {getattr(st.session_state.uploaded_image, 'name', 'Uploaded Image')}"

if current_image is not None:
    if st.session_state.analysis_results is None or st.button("🔄 Re-analyze"):
        with st.spinner("Running CNN inference..."):
            (results, high_risk_count, borderline_count, total_models,
             abcd_features, abcd_score, edges, mask) = run_full_analysis(
                current_image, selected_cnns
            )
            st.session_state.analysis_results = {
                'results':          results,
                'high_risk_count':  high_risk_count,
                'borderline_count': borderline_count,
                'total_models':     total_models,
                'abcd_features':    abcd_features,
                'abcd_score':       abcd_score,
                'edges':            edges,
                'mask':             mask,
            }
    else:
        d                = st.session_state.analysis_results
        results          = d['results']
        high_risk_count  = d['high_risk_count']
        borderline_count = d['borderline_count']
        total_models     = d['total_models']
        abcd_features    = d['abcd_features']
        abcd_score       = d['abcd_score']
        edges            = d['edges']
        mask             = d['mask']

    col1, col2 = st.columns([1, 1], gap="large")

    # ── Left Column ───────────────────────────────────────────────
    with col1:
        st.subheader("📸 Image Preview")
        st.image(current_image, caption=image_source_name, use_container_width=True)

        quality_warnings = check_image_suitability(current_image)
        if quality_warnings:
            for w in quality_warnings:
                st.warning(f"⚠️ {w}")

        with st.expander("📋 Image Information", expanded=True):
            col_info1, col_info2 = st.columns(2)
            with col_info1:
                st.write("**Dimensions:**")
                st.write(f"{current_image.size[0]}×{current_image.size[1]} pixels")
                st.write("**Mode:**")
                st.write(current_image.mode)
            with col_info2:
                st.write("**Analysis Time:**")
                st.write(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
                st.write("**Source:**")
                st.write(image_source_name)

            col_btn1, col_btn2 = st.columns(2)
            with col_btn1:
                if st.button("🔄 Change Image", use_container_width=True):
                    st.session_state.camera_image     = None
                    st.session_state.uploaded_image   = None
                    st.session_state.analysis_results = None
                    st.rerun()
            with col_btn2:
                buf = io.BytesIO()
                current_image.save(buf, format="PNG")
                st.download_button(
                    label="💾 Save Image",
                    data=buf.getvalue(),
                    file_name=f"skin_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                    mime="image/png",
                    use_container_width=True
                )

        if show_abcd:
            st.subheader("📊 ABCD Feature Analysis")
            col_a, col_b, col_c, col_d = st.columns(4)
            with col_a:
                st.metric("A: Asymmetry", f"{abcd_features['Asymmetry']:.2f}", help="0=symmetrical, 1=asymmetrical")
                if abcd_features['Asymmetry'] > 0.45: st.caption("⚠️ Concerning")
            with col_b:
                st.metric("B: Border", f"{abcd_features['Border']:.2f}", help="0=smooth, 1=irregular")
                if abcd_features['Border'] > 0.45: st.caption("⚠️ Concerning")
            with col_c:
                st.metric("C: Color", f"{abcd_features['Color']:.2f}", help="0=uniform, 1=varied")
                if abcd_features['Color'] > 0.4: st.caption("⚠️ Concerning")
            with col_d:
                st.metric("D: Diameter", f"{abcd_features['Diameter']:.1f} mm", help="Size in mm")
                if abcd_features['Diameter'] > 6: st.caption("⚠️ >6mm")

            st.markdown("---")
            st.metric("Overall ABCD Score", f"{abcd_score:.1f}/100")
            st.progress(min(abcd_score / 100, 1.0))

            if edges is not None and mask is not None:
                fig, axes = plt.subplots(1, 3, figsize=(10, 3))
                plt.style.use('dark_background')
                axes[0].imshow(current_image);      axes[0].set_title('Original Image', color='white'); axes[0].axis('off')
                axes[1].imshow(edges, cmap='gray'); axes[1].set_title('Edge Detection',  color='white'); axes[1].axis('off')
                axes[2].imshow(mask,  cmap='gray'); axes[2].set_title('Lesion Area',     color='white'); axes[2].axis('off')
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.style.use('default')

    # ── Right Column ──────────────────────────────────────────────
    with col2:
        st.subheader("🤖 AI Model Analysis")

        if not results:
            st.warning("No models selected. Please select at least one model in the sidebar.")
        else:
            for result in results:
                if result.get('error'):
                    st.error(f"**{result['Model']}**: {result['Prediction']}")
                    continue

                is_cnn = result.get('is_cnn', False)

                if 'HIGH RISK' in result['Prediction']:
                    card_class = "high-risk"
                    risk_color = "#FF4444"
                elif 'BORDERLINE' in result['Prediction']:
                    card_class = "borderline"
                    risk_color = "#FFA500"
                else:
                    card_class = "low-risk"
                    risk_color = "#00C851"

                cnn_badge = '<span class="cnn-badge">DEEP LEARNING</span>' if is_cnn else ''

                st.markdown(f"""
                <div class="model-card {card_class}{'  cnn-card' if is_cnn else ''}">
                    <div style="font-size: 1.2rem; font-weight: 600; color: #FFFFFF; margin-bottom: 10px;">
                        {result['Model']}{cnn_badge}
                    </div>
                    <div style="font-size: 1.1rem; margin: 10px 0; color: {risk_color};">{result['Prediction']}</div>
                    <div class="model-detail-grid">
                        <div class="model-detail-label">Confidence:</div>
                        <div class="model-detail-value">{result['Confidence']}</div>
                        <div class="model-detail-label">ABCD Score:</div>
                        <div class="model-detail-value">{result['ABCD Score']}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # ── Overall Assessment ────────────────────────────────
            st.subheader("📋 Medical Assessment")

            if total_models == 0:
                st.error("No models loaded. Please train models first.")
            elif high_risk_count > total_models / 2:
                st.error("**🚨 HIGH CONCERN**")
                st.write(f"*{high_risk_count}/{total_models} models indicate high risk*")
                st.write("""
**Immediate Actions:**
1. Consult dermatologist within 1–2 weeks
2. Document lesion size and characteristics
3. Avoid sun exposure to area
4. Monitor for rapid changes
                """)
            elif high_risk_count > 0 or borderline_count > total_models / 2:
                st.warning("**⚠️ SUSPICIOUS**")
                st.write(f"*{high_risk_count} high risk, {borderline_count} borderline out of {total_models} models*")
                st.write("""
**Further Evaluation:**
1. Schedule dermatologist appointment
2. Regular monitoring (monthly checks)
3. Photograph for comparison
4. Report any changes
                """)
            else:
                st.success("**✅ LIKELY BENIGN**")
                st.write(f"*{total_models}/{total_models} models indicate low risk*")
                st.write("""
**Monitoring Guidelines:**
1. Regular self-examination (monthly)
2. Annual skin check with dermatologist
3. Use sun protection
4. Watch for any changes
                """)

            # ── Model Details Table ───────────────────────────────
            if show_details and results:
                st.subheader("🔍 Model Details")
                details_data = []
                for r in results:
                    if r.get('error'):
                        continue
                    flags = []
                    if r['Asymmetry'] > 0.45: flags.append("Asymmetry ⚠️")
                    if r['Border']    > 0.45: flags.append("Border ⚠️")
                    if r['Color']     > 0.4:  flags.append("Color ⚠️")
                    if r['Diameter']  > 6:    flags.append("Diameter ⚠️")
                    details_data.append({
                        'Model':      r['Model'],
                        'Prediction': r['Prediction'],
                        'Confidence': r['Confidence'],
                        'Asymmetry':  f"{r['Asymmetry']:.2f}",
                        'Border':     f"{r['Border']:.2f}",
                        'Color':      f"{r['Color']:.2f}",
                        'Diameter':   f"{r['Diameter']:.1f} mm",
                        'Flags':      ", ".join(flags) if flags else "All normal ✅"
                    })
                if details_data:
                    st.dataframe(pd.DataFrame(details_data), hide_index=True, use_container_width=True)

else:
    st.info("👆 **Select an image source in the sidebar to begin analysis**")
    st.markdown("""
    <div style='text-align: center; padding: 3rem 1rem;'>
        <h3>🔬 Skin Cancer Detection System</h3>
        <p>Analyze skin lesions using MobileNetV2, EfficientNetB3, and ResNet50 CNNs + ABCD analysis</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🎯 For Best Results:")
    col_tips1, col_tips2 = st.columns(2)
    with col_tips1:
        st.write("**Image Quality**")
        st.write("• Good lighting conditions")
        st.write("• Clear focus on lesion")
        st.write("• Fill frame with lesion")
    with col_tips2:
        st.write("**Preparation**")
        st.write("• Remove hair from area")
        st.write("• No jewelry or makeup")
        st.write("• Use consistent lighting")

# ── Footer ────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; font-size: 0.9em;'>
    <p>🔬 Skin Cancer AI Project | B.Tech Computer Science</p>
    <p>Deep Learning: MobileNetV2 · EfficientNetB3 · ResNet50 | ABCD Analysis</p>
    <p>Developed By: Ishaan Dadhwal</p>
</div>
""", unsafe_allow_html=True)