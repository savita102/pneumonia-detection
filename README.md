# 🩺 Pneumonia Detection using Deep Learning (CNN)

This project is a **Deep Learning web application** that detects **Pneumonia from Chest X-ray images** using a **Convolutional Neural Network (CNN)** built with **PyTorch** and deployed using **Streamlit**.

The user can upload a chest X-ray image, and the model predicts whether the image indicates **Pneumonia** or **Normal** lungs along with prediction confidence.

---

## 🚀 Live Demo

Access the deployed application here:

(https://pneumonia-cnn-detector.streamlit.app/)

---

## 📌 Features

* Upload chest X-ray images
* Deep learning prediction using CNN
* Displays prediction result (Pneumonia / Normal)
* Shows prediction confidence percentage
* Simple and interactive web interface using Streamlit

---

## 🧠 Model Architecture

The model is a **Convolutional Neural Network (CNN)** with:

* 3 Convolutional Layers
* ReLU Activation
* MaxPooling
* Fully Connected Layers
* Dropout for regularization

The model is trained using **Binary Cross Entropy Loss** for binary classification.

---

## 🛠 Tech Stack

* Python
* PyTorch
* Torchvision
* Streamlit
* NumPy
* Pillow
* Scikit-learn

---

## 📂 Project Structure

```
pneumonia-detection
│
├── app.py              # Streamlit web application
├── train.py            # Model training script
├── model.pth           # Trained CNN model
├── requirements.txt    # Project dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

Clone the repository:

```
git clone https://github.com/savita102/pneumonia-detection.git
```

Navigate to the project folder:

```
cd pneumonia-detection
```

Create virtual environment (optional):

```
python -m venv venv
```

Activate environment:

Windows:

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Start the Streamlit app:

```
streamlit run app.py
```

The application will run at:

```
http://localhost:8501
```

---

## 🧪 Model Training

To train the CNN model again:

```
python train.py
```

This will generate the trained model file:

```
model.pth
```

---

## 🌐 Deployment

This application can be deployed easily using **Streamlit Cloud**.

Steps:

1. Push the project to GitHub
2. Go to Streamlit Cloud
3. Connect your GitHub repository
4. Select `app.py` as the entry file
5. Deploy the application

---

## 📊 Example Output

* 🔴 Pneumonia Detected
* 🟢 Normal

With prediction confidence percentage.

---

## 📌 Future Improvements

* Grad-CAM heatmap visualization
* Higher accuracy model (ResNet / EfficientNet)
* Larger medical dataset training
* Mobile-friendly UI

---

## 👨‍💻 Author

Savita | Aspiring Machine Learning Engineer

---
