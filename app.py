import streamlit as st
import os
import pandas as pd
import matplotlib.pyplot as plt
from src.prediction import load_model, preprocess_image, predict, CLASS_NAMES

# Set page config
st.set_page_config(page_title="WasteAI - Intelligent Waste Detection", layout="wide")

# --- CUSTOM CSS FOR STYLING ---
st.markdown("""
<style>
    .reportview-container { background: #f0f2f6 }
    .big-font { font-size:30px !important; font-weight: bold; color: #2e7d32; }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR ---
st.sidebar.title("♻️ WasteAI Navigation")
page = st.sidebar.radio("Go to", ["Home", "Waste Detection", "Model Comparison"])

# --- HOME PAGE ---
if page == "Home":
    st.title("♻️ WasteAI – Intelligent Waste Detection System")
    st.markdown("### Welcome to the AI-Powered Waste Classifier")
    st.write("""
    This application uses Deep Learning to automatically classify waste images into **6 categories**: 
    Cardboard, Glass, Metal, Paper, Plastic, and Trash.
    
    **Project Objectives:**
    *   Compare a Custom CNN built from scratch against Transfer Learning models (MobileNetV2, ResNet50).
    *   Provide a functional tool to aid in automated waste segregation.
    *   Achieve high accuracy on the Garbage Classification V2 dataset (7,463 images).
    """)
    
    st.info("👈 Use the sidebar to navigate to the Waste Detection tab to upload an image and make a prediction.")
    
    st.markdown("---")
    st.subheader("📊 Model Performance Overview (Validation Set)")
    data = {
        "Model": ["Custom CNN", "MobileNetV2", "ResNet50"],
        "Validation Accuracy": ["51.8%", "75.7%", "82.6%"],
        "Architecture Type": ["From Scratch", "Transfer Learning", "Transfer Learning"]
    }
    st.table(pd.DataFrame(data))

# --- DETECTION PAGE ---
elif page == "Waste Detection":
    st.title("🔍 Waste Detection")
    
    # Model Selection
    model_choice = st.selectbox("Select Model Architecture", ["ResNet50", "MobileNetV2", "Custom CNN"])
    
    st.write("Upload an image or take a picture to classify the waste.")
    
    # File uploader & Camera input
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    camera_file = st.camera_input("Or take a picture")
    
    # Use whichever file is provided
    image_to_process = uploaded_file if uploaded_file else camera_file
    
    if image_to_process is not None:
        # Show image preview
        st.image(image_to_process, caption='Uploaded Image', width=300)
        
        if st.button("Predict Waste Category"):
            with st.spinner(f"Loading {model_choice} and analyzing image..."):
                try:
                    # Load Model
                    model = load_model(model_choice)
                    
                    # Preprocess
                    processed_img, original_img = preprocess_image(image_to_process, model_choice)
                    
                    # Predict
                    pred_class, confidence, all_probs, top3 = predict(model, processed_img)
                    
                    # Display Results based on confidence
                    if confidence > 70:
                        st.success("High Confidence Prediction")
                        st.markdown(f"<div class='big-font'>Predicted: {pred_class} ({confidence:.1f}%)</div>", unsafe_allow_html=True)
                    elif confidence > 40:
                        st.warning("Moderate Confidence Prediction")
                        st.markdown(f"<div class='big-font'>Predicted: {pred_class} ({confidence:.1f}%)</div>", unsafe_allow_html=True)
                    else:
                        st.error("Low Confidence - The image may not be clear waste or contains mixed items.")
                        st.markdown(f"<div class='big-font'>Best Guess: {pred_class} ({confidence:.1f}%)</div>", unsafe_allow_html=True)
                    
                    # Bar chart of probabilities
                    st.subheader("Class Probability Distribution")
                    prob_df = pd.DataFrame({"Class": CLASS_NAMES, "Probability": all_probs})
                    st.bar_chart(prob_df.set_index("Class"))
                    
                    # Top 3
                    st.write("### Top 3 Predictions:")
                    for i, (cls, prob) in enumerate(top3):
                        st.write(f"{i+1}. **{cls}** - {prob:.1f}%")
                        
                except Exception as e:
                    st.error(f"Error loading model or processing image: {e}")
                    st.info("Make sure the .keras files are in the 'models' folder!")

# --- MODEL COMPARISON PAGE ---
elif page == "Model Comparison":
    st.title("📊 Model Comparison & Evaluation")
    st.write("Detailed comparison of the three deep learning architectures trained for this project.")
    
    st.subheader("1. Performance Table")
    data = {
        "Model": ["Custom CNN", "MobileNetV2", "ResNet50"],
        "Val Accuracy": ["51.8%", "75.7%", "82.6%"],
        "Test Accuracy": ["TBD", "TBD", "81.3%"], 
        "Model Size (approx)": ["~2 MB", "~14 MB", "~98 MB"],
        "Inference Speed": ["Fast", "Very Fast", "Moderate"]
    }
    st.table(pd.DataFrame(data))
    
    st.subheader("2. Why ResNet50 Won")
    st.write("""
    While MobileNetV2 is incredibly efficient and fast, ResNet50 achieved the highest validation accuracy (82.6%). 
    This is because ResNet50's deeper architecture (50 layers with residual connections) is better at extracting 
    complex visual features (like the difference between clear glass and clear plastic) than MobileNetV2's depth-wise separable convolutions.
    
    However, for a mobile application, MobileNetV2 would be the better choice due to its vastly smaller file size and faster inference time.
    """)
    
    st.subheader("3. Visualizations")
    st.write("*(If you downloaded the images from Colab to reports/figures, they will show here)*")
    if os.path.exists("reports/figures/confusion_matrix_resnet.png"):
        st.image("reports/figures/confusion_matrix_resnet.png", caption="ResNet50 Confusion Matrix")
    else:
        st.info("Download confusion_matrix_resnet.png from Colab and place it in reports/figures/ to view it here.")