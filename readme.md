# ♻️ WasteAI – Intelligent Waste Detection System

An AI-powered deep learning application that classifies waste images into six categories: **Cardboard, Glass, Metal, Paper, Plastic, and Trash**. 

This project was developed as a final submission for the Artificial Neural Networks and Deep Learning course. It compares a Custom CNN built from scratch against two Transfer Learning architectures (MobileNetV2 and ResNet50).

## 📊 Model Performance (Test Set)
| Model | Architecture Type | Test Accuracy | Macro F1-Score |
| :--- | :--- | :--- | :--- |
| Custom CNN | 4-Block CNN from Scratch | 21.0% *(Mode Collapse)* | 0.06 |
| MobileNetV2 | Transfer Learning (ImageNet) | 75.0% | 0.74 |
| ResNet50 | Transfer Learning (ImageNet) | **84.0%** | **0.84** |

## 📈 Per-Class Performance (F1-Score)
| Class | Custom CNN | MobileNetV2 | ResNet50 |
| :--- | :--- | :--- | :--- |
| Cardboard | 0.00 | 0.77 | **0.89** |
| Glass | 0.00 | 0.72 | **0.81** |
| Metal | 0.00 | 0.79 | **0.88** |
| Paper | 0.00 | 0.79 | **0.88** |
| Plastic | 0.35 | 0.75 | **0.81** |
| Trash | 0.00 | 0.64 | **0.75** |

*ResNet50 achieved the highest F1-score across every single class.*
## 📂 Dataset
The model was trained on the **Garbage Classification V2** dataset (filtered to 6 classes).
* Total Images used: 7,463
* Training: 5,222 | Validation: 1,119 | Test: 1,122
* Data was processed using **Stratified Splitting** and heavy **Data Augmentation**.

## 🚀 How to Run This Project Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/WasteAI.git
   cd WasteAI

2. Install dependencies:

 bash
pip install -r requirements.txt

3. Download the Dataset:
You must download the dataset from Kaggle and place the 6 class folders inside data/raw/dataset/.
Download Link

4. **Download Pre-trained Models:**
   Download the `.keras` files from our GitHub Releases page:
   **[Download Models Here](https://github.com/YOUR_USERNAME/WasteAI/releases)**
   
   Place the downloaded `.keras` files directly inside the `models/` folder.

5. Run the Streamlit App:

 bash
streamlit run app.py
The app will open in your browser at http://localhost:8501.