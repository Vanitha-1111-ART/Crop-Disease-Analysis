import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="CropCare AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "combined_best_model.pth"

CLASSES_PATH = BASE_DIR / "models" / "combined_classes.json"


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.html("""
<style>

/* =====================================================
   GLOBAL
===================================================== */

.stApp {

    background:
        radial-gradient(
            circle at 5% 5%,
            rgba(94,159,58,0.10),
            transparent 25%
        ),

        radial-gradient(
            circle at 95% 10%,
            rgba(246,201,40,0.10),
            transparent 25%
        ),

        #FFF8E7;
}


.block-container {

    max-width: 1180px;

    padding-top: 1.8rem;

    padding-bottom: 3rem;
}


/* =====================================================
   SIDEBAR
===================================================== */

[data-testid="stSidebar"] {

    background:
        linear-gradient(
            180deg,
            #173B22 0%,
            #245B2A 55%,
            #1C4923 100%
        );

    border-right: none;

    min-width: 270px;
    max-width: 270px;
}


[data-testid="stSidebar"] > div:first-child {

    padding: 22px 17px;
}


/* Sidebar logo */

.sidebar-logo {

    background: rgba(255,255,255,0.09);

    border: 1px solid rgba(255,255,255,0.10);

    border-radius: 20px;

    padding: 20px 12px;

    text-align: center;

    margin-bottom: 24px;
}


.sidebar-logo-icon {

    font-size: 42px;

    line-height: 1;
}


.sidebar-logo-title {

    color: white;

    font-size: 22px;

    font-weight: 800;

    margin-top: 9px;
}


.sidebar-logo-subtitle {

    color: rgba(255,255,255,0.68);

    font-size: 11px;

    margin-top: 4px;
}


/* Sidebar section */

.sidebar-section {

    color: #BFDDB9;

    font-size: 10px;

    font-weight: 800;

    letter-spacing: 1.3px;

    margin-top: 20px;

    margin-bottom: 9px;

    padding-left: 8px;
}


/* Sidebar menu */

.sidebar-item {

    color: rgba(255,255,255,0.82);

    padding: 11px 13px;

    border-radius: 12px;

    margin: 4px 0;

    font-size: 14px;

    transition: 0.2s;
}


.sidebar-item:hover {

    background: rgba(255,255,255,0.09);

    color: white;
}


.sidebar-active {

    background: rgba(255,255,255,0.14);

    border-left: 4px solid #F6C928;

    color: white;

    font-weight: 700;
}


/* Status */

.sidebar-status {

    background: rgba(255,255,255,0.08);

    border: 1px solid rgba(255,255,255,0.09);

    border-radius: 16px;

    padding: 15px;

    margin-top: 5px;
}


.status-label {

    color: #BFDDB9;

    font-size: 10px;

    font-weight: 700;

    letter-spacing: 0.8px;
}


.status-online {

    color: white;

    font-size: 14px;

    font-weight: 700;

    margin-top: 7px;
}


.status-dot {

    color: #72D572;
}


.status-info {

    color: rgba(255,255,255,0.62);

    font-size: 11px;

    margin-top: 6px;

    line-height: 1.6;
}


/* Tip */

.sidebar-tip {

    background:
        linear-gradient(
            135deg,
            rgba(246,201,40,0.16),
            rgba(255,255,255,0.07)
        );

    border: 1px solid rgba(246,201,40,0.18);

    border-radius: 16px;

    padding: 15px;

    margin-top: 18px;
}


.sidebar-tip-title {

    color: white;

    font-size: 13px;

    font-weight: 700;
}


.sidebar-tip-text {

    color: rgba(255,255,255,0.68);

    font-size: 11px;

    line-height: 1.5;

    margin-top: 5px;
}


/* =====================================================
   HERO
===================================================== */

.hero {

    background:
        linear-gradient(
            135deg,
            #245B2A 0%,
            #347A38 55%,
            #5E9F3A 100%
        );

    border-radius: 26px;

    padding: 31px 35px;

    color: white;

    box-shadow:
        0 16px 38px rgba(36,91,42,0.18);

    margin-bottom: 22px;

    position: relative;

    overflow: hidden;
}


.hero:after {

    content: "🌿";

    position: absolute;

    right: 30px;

    top: -12px;

    font-size: 105px;

    opacity: 0.10;
}


.hero-title {

    font-size: 36px;

    font-weight: 800;

    letter-spacing: -0.8px;
}


.hero-subtitle {

    font-size: 15px;

    margin-top: 5px;

    opacity: 0.90;
}


.hero-badge {

    display: inline-block;

    background: rgba(255,255,255,0.14);

    padding: 7px 13px;

    border-radius: 30px;

    font-size: 11px;

    margin-top: 15px;
}


/* =====================================================
   STAT CARDS
===================================================== */

.stat-card {

    background: rgba(255,255,255,0.96);

    border: 1px solid rgba(36,91,42,0.07);

    border-radius: 18px;

    padding: 17px 12px;

    text-align: center;

    box-shadow:
        0 7px 22px rgba(36,91,42,0.06);
}


.stat-icon {

    font-size: 24px;
}


.stat-value {

    color: #245B2A;

    font-size: 20px;

    font-weight: 800;

    margin-top: 4px;
}


.stat-label {

    color: #737B74;

    font-size: 11px;

    margin-top: 3px;
}


/* =====================================================
   SECTION
===================================================== */

.section-title {

    color: #173B22;

    font-size: 22px;

    font-weight: 800;

    margin-top: 28px;
}


.section-subtitle {

    color: #707870;

    font-size: 13px;

    margin-top: 4px;

    margin-bottom: 15px;
}


/* =====================================================
   MAIN CARDS
===================================================== */

.main-card {

    background: white;

    border-radius: 22px;

    padding: 24px;

    border: 1px solid rgba(36,91,42,0.07);

    box-shadow:
        0 10px 30px rgba(36,91,42,0.07);
}


.card-title {

    color: #245B2A;

    font-size: 19px;

    font-weight: 800;
}


.card-description {

    color: #727A73;

    font-size: 12px;

    margin-top: 5px;

    margin-bottom: 15px;
}


/* =====================================================
   UPLOAD
===================================================== */

[data-testid="stFileUploader"] {

    background: #F4F9EF;

    border: 2px dashed #8DB77B;

    border-radius: 16px;

    padding: 5px;
}


/* =====================================================
   IMAGE
===================================================== */

[data-testid="stImage"] img {

    border-radius: 17px;

    border: 1px solid rgba(36,91,42,0.08);

    box-shadow:
        0 7px 20px rgba(0,0,0,0.07);
}


/* =====================================================
   BUTTON
===================================================== */

.stButton > button {

    width: 100%;

    border: none;

    border-radius: 13px;

    padding: 12px 18px;

    background:
        linear-gradient(
            135deg,
            #245B2A,
            #5E9F3A
        );

    color: white;

    font-size: 14px;

    font-weight: 700;

    box-shadow:
        0 7px 17px rgba(36,91,42,0.18);

    transition: 0.2s;
}


.stButton > button:hover {

    transform: translateY(-1px);

    box-shadow:
        0 10px 22px rgba(36,91,42,0.24);
}


/* =====================================================
   READY BOX
===================================================== */

.ready-box {

    background:
        linear-gradient(
            145deg,
            #F5F9F1,
            #EDF5E8
        );

    border-radius: 17px;

    padding: 42px 20px;

    text-align: center;

    margin-top: 15px;

    border: 1px solid #E2EDDC;
}


.ready-icon {

    font-size: 45px;
}


.ready-title {

    color: #245B2A;

    font-size: 16px;

    font-weight: 700;

    margin-top: 8px;
}


.ready-text {

    color: #7A817B;

    font-size: 12px;

    margin-top: 4px;
}


/* =====================================================
   RESULT
===================================================== */

.result-card {

    background: white;

    border-radius: 22px;

    padding: 25px;

    margin-top: 24px;

    border: 1px solid rgba(36,91,42,0.07);

    box-shadow:
        0 12px 32px rgba(36,91,42,0.09);
}


.result-header {

    color: #245B2A;

    font-size: 17px;

    font-weight: 800;
}


.result-disease {

    color: #173B22;

    font-size: 27px;

    font-weight: 800;

    margin-top: 10px;
}


.result-caption {

    color: #7A817C;

    font-size: 12px;

    margin-top: 3px;
}


.confidence-box {

    background: #F3F8ED;

    border-radius: 15px;

    padding: 15px;

    margin-top: 17px;
}


.confidence-label {

    color: #687168;

    font-size: 11px;
}


.confidence-value {

    color: #245B2A;

    font-size: 24px;

    font-weight: 800;

    margin-top: 2px;
}


/* =====================================================
   FOOTER
===================================================== */

.footer {

    text-align: center;

    margin-top: 35px;

    padding-top: 18px;

    border-top: 1px solid rgba(36,91,42,0.08);

    color: #7A817A;

    font-size: 11px;
}


/* =====================================================
   STREAMLIT CLEANUP
===================================================== */

#MainMenu {

    visibility: hidden;
}

header {

    visibility: hidden;
}

footer {

    visibility: hidden;
}

</style>
""")


# =========================================================
# LOAD CLASSES
# =========================================================

@st.cache_resource
def load_classes():

    with open(CLASSES_PATH, "r") as f:

        classes = json.load(f)

    return classes


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    classes = load_classes()

    num_classes = len(classes)

    model = models.mobilenet_v3_small(
        weights=None
    )

    model.classifier[3] = nn.Linear(
        model.classifier[3].in_features,
        num_classes
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device
    )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint["state_dict"]

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(device)

    model.eval()

    return model


# =========================================================
# IMAGE TRANSFORM
# =========================================================

transform = transforms.Compose([

    transforms.Resize(
        (224, 224)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],

        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


# =========================================================
# PREDICTION
# =========================================================

def predict_image(image):

    model = load_model()

    classes = load_classes()

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
        )

    index = predicted_class.item()

    confidence_value = confidence.item()

    prediction = classes[index]

    return prediction, confidence_value


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.html("""
    <div class="sidebar-logo">

        <div class="sidebar-logo-icon">
            🌿
        </div>

        <div class="sidebar-logo-title">
            CropCare AI
        </div>

        <div class="sidebar-logo-subtitle">
            Smart Crop Health Assistant
        </div>

    </div>
    """)


    st.html("""
    <div class="sidebar-section">
        MAIN MENU
    </div>

    <div class="sidebar-item sidebar-active">
        🏠 &nbsp; Dashboard
    </div>

    <div class="sidebar-item">
        🔬 &nbsp; Disease Detection
    </div>

    <div class="sidebar-item">
        🌱 &nbsp; Supported Crops
    </div>

    <div class="sidebar-item">
        🤖 &nbsp; AI Model
    </div>

    <div class="sidebar-item">
        ℹ️ &nbsp; About
    </div>
    """)


    st.html("""
    <div class="sidebar-section">
        MODEL STATUS
    </div>

    <div class="sidebar-status">

        <div class="status-label">
            SYSTEM STATUS
        </div>

        <div class="status-online">
            <span class="status-dot">●</span>
            &nbsp; AI Model Online
        </div>

        <div class="status-info">
            MobileNetV3<br>
            73 Disease Classes<br>
            Image Classification
        </div>

    </div>
    """)


    st.html("""
    <div class="sidebar-section">
        QUICK TIP
    </div>

    <div class="sidebar-tip">

        <div class="sidebar-tip-title">
            🌾 Better Detection
        </div>

        <div class="sidebar-tip-text">
            Upload a clear image of
            the affected leaf for
            better AI prediction.
        </div>

    </div>
    """)


# =========================================================
# HERO
# =========================================================

st.html("""
<div class="hero">

    <div class="hero-title">
        🌿 CropCare AI
    </div>

    <div class="hero-subtitle">
        Intelligent Crop Disease Detection using Deep Learning
    </div>

    <div class="hero-badge">
        ✨ MobileNetV3 &nbsp;•&nbsp; 73 Disease Classes
        &nbsp;•&nbsp; Image Classification
    </div>

</div>
""")


# =========================================================
# STATISTICS
# =========================================================

classes = load_classes()

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.html(f"""
    <div class="stat-card">

        <div class="stat-icon">
            🌱
        </div>

        <div class="stat-value">
            {len(classes)}
        </div>

        <div class="stat-label">
            Disease Classes
        </div>

    </div>
    """)


with col2:

    st.html("""
    <div class="stat-card">

        <div class="stat-icon">
            🤖
        </div>

        <div class="stat-value">
            MobileNetV3
        </div>

        <div class="stat-label">
            Deep Learning
        </div>

    </div>
    """)


with col3:

    st.html("""
    <div class="stat-card">

        <div class="stat-icon">
            🖼️
        </div>

        <div class="stat-value">
            Image AI
        </div>

        <div class="stat-label">
            Classification
        </div>

    </div>
    """)


with col4:

    st.html(f"""
    <div class="stat-card">

        <div class="stat-icon">
            ⚡
        </div>

        <div class="stat-value">
            {"GPU" if torch.cuda.is_available() else "CPU"}
        </div>

        <div class="stat-label">
            Processing
        </div>

    </div>
    """)


# =========================================================
# SECTION TITLE
# =========================================================

st.html("""
<div class="section-title">
    🔬 Analyze Your Crop
</div>

<div class="section-subtitle">
    Upload a clear crop leaf image and let the AI
    identify the most likely disease.
</div>
""")


# =========================================================
# MAIN AREA
# =========================================================

left, right = st.columns(
    [1.1, 0.9],
    gap="large"
)


# =========================================================
# LEFT — UPLOAD
# =========================================================

with left:

    st.html("""
    <div class="main-card">

        <div class="card-title">
            📷 Upload Leaf Image
        </div>

        <div class="card-description">
            Choose a clear image of the affected crop leaf.
        </div>

    </div>
    """)


    uploaded_file = st.file_uploader(
        "Upload image",
        type=[
            "jpg",
            "jpeg",
            "png"
        ],
        label_visibility="collapsed"
    )


    if uploaded_file is not None:

        image = Image.open(
            uploaded_file
        )

        st.image(
            image,
            caption="Uploaded Crop Leaf",
            use_container_width=True
        )

    else:

        st.html("""
        <div class="main-card"
             style="
                text-align:center;
                margin-top:10px;
             ">

            <div style="
                font-size:55px;
                margin-top:15px;
            ">
                🍃
            </div>

            <div class="card-title">
                Upload a Leaf Image
            </div>

            <div class="card-description">
                JPG, JPEG or PNG
            </div>

        </div>
        """)


# =========================================================
# RIGHT — ANALYSIS
# =========================================================

with right:

    st.html("""
    <div class="main-card">

        <div class="card-title">
            🧠 AI Disease Analysis
        </div>

        <div class="card-description">
            MobileNetV3 will analyze the uploaded
            leaf image.
        </div>

    </div>
    """)


    if uploaded_file is None:

        st.html("""
        <div class="ready-box">

            <div class="ready-icon">
                🔍
            </div>

            <div class="ready-title">
                Ready to Analyze
            </div>

            <div class="ready-text">
                Upload an image to begin
            </div>

        </div>
        """)

    else:

        st.html("""
        <div class="ready-box">

            <div class="ready-icon">
                🤖
            </div>

            <div class="ready-title">
                Image Ready
            </div>

            <div class="ready-text">
                AI model is ready for prediction
            </div>

        </div>
        """)


        st.write("")


        if st.button(
            "🔍  Analyze Crop Disease",
            use_container_width=True
        ):

            with st.spinner(
                "🤖 AI is analyzing the leaf..."
            ):

                try:

                    prediction, confidence = predict_image(
                        image
                    )

                    st.session_state[
                        "prediction"
                    ] = prediction

                    st.session_state[
                        "confidence"
                    ] = confidence

                except Exception as e:

                    st.error(
                        f"Prediction error: {e}"
                    )


# =========================================================
# RESULT
# =========================================================

if "prediction" in st.session_state:

    prediction = st.session_state[
        "prediction"
    ]

    confidence = st.session_state[
        "confidence"
    ]


    readable_name = (
        prediction
        .replace("___", " — ")
        .replace("_", " ")
    )


    percentage = confidence * 100


    st.html(f"""
    <div class="result-card">

        <div class="result-header">
            🦠 AI Detection Result
        </div>

        <div class="result-disease">
            {readable_name}
        </div>

        <div class="result-caption">
            Most likely class predicted by
            the MobileNetV3 model
        </div>

        <div class="confidence-box">

            <div class="confidence-label">
                AI Confidence
            </div>

            <div class="confidence-value">
                {percentage:.2f}%
            </div>

        </div>

    </div>
    """)


    st.progress(
        float(confidence)
    )


    if confidence >= 0.90:

        st.success(
            "🟢 High confidence prediction"
        )

    elif confidence >= 0.70:

        st.warning(
            "🟡 Moderate confidence prediction"
        )

    else:

        st.warning(
            "🟠 Low confidence — try uploading "
            "a clearer leaf image."
        )


# =========================================================
# FOOTER
# =========================================================

st.html("""
<div class="footer">

    🌿 <b>CropCare AI</b>

    &nbsp;•&nbsp;

    Deep Learning based Crop Disease Classification

    <br><br>

    MobileNetV3 &nbsp;•&nbsp;
    73 Classes &nbsp;•&nbsp;
    Image Classification

</div>
""")