import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
import io

# ------------------ Page Config ------------------
st.set_page_config(
    page_title="Ocean Plastic Detector",
    page_icon="🌊",
    layout="wide"
)

# ------------------ Custom CSS ------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background-image: url("https://images.unsplash.com/photo-1507525428034-b723cf961d3e");
    background-size: cover;
    background-attachment: fixed;
}

/* Title gradient */
.main-title {
    text-align:center;
    font-size:55px;
    font-weight:900;
    background: linear-gradient(90deg,#0f2027,#2c5364);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

/* Subtitle */
.subtitle {
    text-align:center;
    font-size:20px;
    font-weight:600;
    color:black;
}

/* Upload label */
label {
    font-weight:bold;
    color:black !important;
}

/* Uploaded file name */
[data-testid="stFileUploaderFileName"]{
    color:black !important;
    font-weight:bold;
}

/* Browse files button */
[data-testid="stFileUploader"] button{
    background-color:#0077b6 !important;
    color:white !important;
    font-weight:bold;
    border-radius:10px;
    padding:8px 18px;
}

/* Result card */
.result-box{
    backdrop-filter: blur(10px);
    background: rgba(255,255,255,0.85);
    padding:35px;
    border-radius:20px;
    text-align:center;
    box-shadow:0px 10px 25px rgba(0,0,0,0.3);
}

/* Progress bar background */
.bar{
    height:22px;
    background:#ddd;
    border-radius:12px;
    overflow:hidden;
}

/* Progress fill */
.bar-fill{
    height:100%;
}

</style>
""", unsafe_allow_html=True)

# ------------------ Title ------------------
st.markdown("<h1 class='main-title'>🌊 Ocean Plastic Detection</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Detect plastic waste in ocean images instantly</p>", unsafe_allow_html=True)

# ------------------ Sidebar ------------------
st.sidebar.header("⚙️ Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold",0.5,1.0,0.75,0.01)
st.sidebar.write("Upload an ocean image to detect plastic waste.")

# ------------------ Load Model ------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("ocean_plastic_model (1).h5")

model = load_model()

# ------------------ Image Upload ------------------
uploaded_file = st.file_uploader("Upload Ocean Image", type=["jpg","jpeg","png"])

# ------------------ Image Preprocessing ------------------
def preprocess_image(image_data):

    img = Image.open(io.BytesIO(image_data)).convert("RGB")

    # Fix rotated images
    img = ImageOps.exif_transpose(img)

    img = ImageOps.fit(img,(224,224))

    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array,axis=0)

    return img_array

# ------------------ Prediction ------------------
if uploaded_file:

    image_data = uploaded_file.read()

    img = Image.open(io.BytesIO(image_data))

    processed_img = preprocess_image(image_data)

    prediction = model.predict(processed_img)[0][0]

    predicted_label = "Plastic Detected" if prediction >= confidence_threshold else "Clean Water"

    confidence = round(
        float(prediction if prediction >= confidence_threshold else 1 - prediction)*100,2
    )

    # Layout
    col1,col2 = st.columns(2)

    # Image column
    with col1:
        st.image(img, caption="Uploaded Image", use_container_width=True)

    # Result column
    with col2:

        if predicted_label=="Plastic Detected":
            color="#ff4b4b"
            icon="🚨"
        else:
            color="#2ecc71"
            icon="🌊"

        st.markdown(f"""
        <div class="result-box">

        <h2 style="color:{color};font-size:38px;">
        {icon} {predicted_label}
        </h2>

        <h3 style="color:black;">
        Confidence: {confidence}%
        </h3>

        <div class="bar">
            <div class="bar-fill" style="
            width:{confidence}%;
            background:{color};
            ">
            </div>
        </div>

        </div>
        """, unsafe_allow_html=True)