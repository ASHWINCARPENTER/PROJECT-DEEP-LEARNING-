import streamlit as st
# import tensorflow as tf (handled in model_utils.py)
from PIL import Image
import numpy as np
from model_utils import load_plant_model, predict_disease
from disease_data import DISEASE_INFO

# Page Configuration
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide"
)

# Custom CSS for a beautiful UI
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #45a049;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
    .disease-name {
        color: #2e7d32;
        font-size: 24px;
        font-weight: bold;
    }
    .confidence {
        color: #666;
        font-size: 16px;
    }
    .section-header {
        color: #1b5e20;
        font-size: 20px;
        font-weight: bold;
        margin-top: 20px;
        border-bottom: 2px solid #4CAF50;
        padding-bottom: 5px;
    }
    </style>
    """, unsafe_allow_html=True)

# sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/628/628283.png", width=100)
    st.title("Plant Health AI")
    st.info("Upload an image of a plant leaf to detect diseases and get treatment suggestions.")
    st.markdown("---")
    st.markdown("### Supported Plants")
    st.write("- Apple\n- Corn\n- Potato\n- Tomato")

# Main Content
st.title("🌿 Plant Disease Detection & Treatment")
st.markdown("Detecting diseases early can save your crops. This AI-powered tool helps you identify issues and suggests the best course of action.")

# Load Model
@st.cache_resource
def get_model():
    return load_plant_model()

model = get_model()

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
    st.subheader("Upload Leaf Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if uploaded_file is not None:
        with st.spinner('Analyzing image...'):
            label, confidence = predict_disease(model, uploaded_file)
            
            st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
            st.markdown(f'<div class="disease-name">Result: {label.replace("___", ": ").replace("_", " ")}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="confidence">Confidence Score: {confidence:.2%}</div>', unsafe_allow_html=True)
            
            if label in DISEASE_INFO:
                info = DISEASE_INFO[label]
                
                st.markdown('<div class="section-header">Description</div>', unsafe_allow_html=True)
                st.write(info["description"])
                
                st.markdown('<div class="section-header">Treatment Suggestions</div>', unsafe_allow_html=True)
                for suggestion in info["treatment"]:
                    st.write(f"- {suggestion}")
            else:
                st.warning("Disease information not found in database.")
            
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.info("Please upload an image to see the diagnosis.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666;">
        Built with ❤️ for sustainable agriculture | Demo Project
    </div>
    """,
    unsafe_allow_html=True
)
