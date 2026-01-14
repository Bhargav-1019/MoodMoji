import cv2
import numpy as np
from tensorflow.keras.models import model_from_json
from tensorflow.keras.preprocessing.image import img_to_array
import config

class EmotionDetector:
    def __init__(self, model_json_path, model_weights_path):
        self.model = self._load_model(model_json_path, model_weights_path)

    def _load_model(self, json_path, weights_path):
        try:
            with open(json_path, 'r') as json_file:
                loaded_model_json = json_file.read()
            model = model_from_json(loaded_model_json)
            model.load_weights(weights_path)
            print("Emotion detection model loaded successfully.")
            return model
        except Exception as e:
            print(f"Error loading emotion model: {e}")
            print("Please ensure you have trained the model first by running train_model.py")
            return None

    def predict_emotion(self, face_roi):
        if self.model is None or face_roi is None:
            return "Neutral"

        # Preprocess the ROI for the model
        roi = cv2.resize(face_roi, (config.IMG_WIDTH, config.IMG_HEIGHT))
        roi = roi.astype('float') / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        # Make prediction
        prediction = self.model.predict(roi, verbose=0)[0]
        emotion_label = config.EMOTIONS[prediction.argmax()]

        return emotion_label