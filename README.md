
# 🌿 PlantDiseaseAI – CropCare AI

An AI-powered crop disease classification application built using Deep Learning and PyTorch.

## 📌 Project Overview

PlantDiseaseAI is a deep learning-based application that analyzes uploaded crop leaf images and predicts their corresponding disease or healthy class.

It uses MobileNetV3-Small to classify leaf images into 73 crop-health categories.

## ✨ Features

- Upload crop leaf images.
- Predict crop disease or healthy condition.
- Classify images into 73 categories.
- Display prediction confidence.
- GPU acceleration when CUDA is available.
- Interactive Streamlit dashboard.

## 🧠 Model Architecture

- Deep Learning Framework: PyTorch
- Model: MobileNetV3-Small
- Input Image Size: 224 × 224
- Output Classes: 73
- Image Preprocessing: Resize, normalization and tensor conversion.

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- Streamlit
- Pillow

## 📂 Project Structure

```text
PlantDiseaseAI/
│
├── models/
│   ├── combined_best_model.pth
│   └── combined_classes.json
│
├── app.py
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd PlantDiseaseAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

## 🔬 How It Works

1. Upload a crop leaf image.
2. The image is resized and normalized.
3. MobileNetV3-Small processes the image.
4. The model predicts the most likely class.
5. The application displays the predicted class and confidence score.

## 🚀 Future Improvements

- Crop-specific disease treatment recommendations.
- Weather-based crop monitoring.
- Farmer-focused AI assistance.
- Mobile-friendly application interface.

## 👩‍💻 Developer

**Vanitha K**

B.Tech – Artificial Intelligence and Data Science

GitHub: https://github.com/Vanitha-1111-ART
