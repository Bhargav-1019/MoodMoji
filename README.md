# 😊 MoodMoji

**MoodMoji** is a real-time emotion detection and emoji mapping system that detects a human face, predicts the facial emotion using a deep learning model, and displays a corresponding emoji.

This project demonstrates an end-to-end **Computer Vision + Deep Learning** pipeline, from training a CNN model to real-time webcam inference.

---

## 🚀 Features
- Real-time face detection using OpenCV (Haar Cascade)
- Emotion classification into **7 basic emotions**
- Emoji mapping based on detected emotion
- Clean UI layout with live video and emoji panel
- Modular and configurable code structure

---

## 🎭 Supported Emotions
- Angry 😠
- Disgust 🤢
- Fear 😨
- Happy 😄
- Neutral 😐
- Sad 😢
- Surprise 😲

---

## 🧠 Model Details
- **Model Type:** Custom Convolutional Neural Network (CNN)
- **Input:** 48×48 grayscale facial images
- **Classes:** 7 emotions
- **Validation Accuracy:** ~55%
- **Purpose:** Baseline model before applying transfer learning

> ⚠️ Note: This CNN model is used as a **baseline**. Future versions will use **MobileNetV2 + MediaPipe** to improve accuracy to 70–80%.

---

## 🛠 Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy

---
