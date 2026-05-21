# 🛸 Aerial Object Classification & Detection

A Deep Learning based web application that classifies aerial images as either **Bird 🐦** or **Drone 🚁** using CNN and Transfer Learning models.

Built using:
- Streamlit
- TensorFlow / Keras
- ResNet50
- MobileNet
- Python

---

# 📌 Project Overview

This project focuses on aerial image classification using Deep Learning techniques.  
The application predicts whether an uploaded aerial image contains a:

- 🐦 Bird
- 🚁 Drone

The system was developed using multiple deep learning architectures including:

- Custom CNN
- ResNet50 (Transfer Learning)
- MobileNet (Transfer Learning)

The final optimized model was deployed using Streamlit with an interactive modern UI supporting:
- Dark / Light themes
- Confidence visualization
- Real-time predictions
- Progress indicators

---

# 🚀 Features

✅ Upload external images  
✅ Real-time prediction  
✅ Confidence score visualization  
✅ Dark / Light theme support  
✅ Interactive Streamlit UI  
✅ Deep Learning based classification  
✅ Transfer Learning implementation  
✅ Optimized prediction pipeline  
✅ Responsive modern interface  
✅ Confidence level indicators  
✅ Dynamic loading animation  

---

# 🧠 Deep Learning Models Used

## 1️⃣ Custom CNN
A Convolutional Neural Network built from scratch using:
- Conv2D
- MaxPooling2D
- Dropout
- Dense Layers

---

## 2️⃣ ResNet50 (Transfer Learning)
Pretrained ResNet50 architecture used for:
- Feature extraction
- Improved classification accuracy
- Fine-tuning top layers

---

## 3️⃣ MobileNet (Transfer Learning)
Lightweight deep learning architecture optimized for:
- Faster inference
- Better deployment performance
- Efficient image classification

---

# ⚙️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| TensorFlow | Deep Learning Framework |
| Keras | Model Building |
| Streamlit | Web Application |
| NumPy | Numerical Operations |
| PIL | Image Processing |
| Matplotlib | Visualization |
| Seaborn | Data Visualization |

---

# 📊 Model Workflow

1. Image Upload  
2. Image Preprocessing  
3. Image Resizing (224 × 224)  
4. Normalization  
5. Deep Learning Prediction  
6. Confidence Score Generation  
7. Result Visualization  

---

# 📈 Model Performance

The transfer learning models achieved better performance compared to the basic CNN model.

### ✅ Best Performing Model:
MobileNet

### 📌 Evaluation Metrics Used:
- Accuracy
- Validation Accuracy
- Loss
- Validation Loss

---

# 🔥 Streamlit Application Features

The deployed application includes:

- Theme switching
- Prediction progress indicator
- Confidence progress bar
- Interactive UI
- Dynamic prediction status
- Responsive layout
- External image testing

---

# 📁 Project Structure

```text
Aerial_Object_Classification/
│
├── data/
│   ├── train/
│   │   ├── bird/
│   │   └── drone/
│   │
│   ├── valid/
│   │   ├── bird/
│   │   └── drone/
│   │
│   └── test/
│       ├── bird/
│       └── drone/
│
├── models/
│   ├── best_model.h5
│   ├── cnn_model.h5
│   ├── resnet50_model.h5
│   └── mobilenet_model.h5
│
├── streamlit_app.py
├── requirements.txt
├── README.md
├── Aerial_Object_Classification_&_Detection.ipynb
├── Aerial_Objectr_Report.docx
├── Aerial_Object_Presentation.pptx
└── yolov8n.pt
```

---

# ▶️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/Aerial-Object-Classification.git
```

---

## 2️⃣ Navigate to Project Folder

```bash
cd Aerial-Object-Classification
```

---

## 3️⃣ Install Requirements

```bash
py -m pip install -r requirements.txt
```

---

## 4️⃣ Run Streamlit Application

```bash
py -m streamlit run streamlit_app.py
```

---

# 📦 Requirements

Main libraries used:

```text
streamlit
tensorflow
numpy
pillow
matplotlib
seaborn
scikit-learn
```

---

# 🌐 Deployment

The application can be deployed using:

- Streamlit Community Cloud
- Render
- Hugging Face Spaces

---

# 📌 Future Improvements

- Real-time webcam detection
- Video classification
- YOLO object detection
- Multi-class aerial object detection
- Grad-CAM visualization
- Cloud deployment optimization

---

# 👨‍💻 Developed By

## Srujay Kokkula

Machine Learning & Deep Learning Project

---

# ⭐ Conclusion

This project demonstrates a complete end-to-end Deep Learning pipeline for aerial image classification using CNN and Transfer Learning techniques.

The application successfully integrates:

- Data preprocessing
- Model training
- Model evaluation
- Transfer learning
- Streamlit deployment
- Interactive user interface

to create a real-world AI application for aerial object classification.

---