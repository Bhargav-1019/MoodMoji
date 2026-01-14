import cv2
import config
from emotion_detector import EmotionDetector
from ui_manager import UIManager

def main():
    print("Starting application...")

    # Load face detector
    try:
        face_cascade = cv2.CascadeClassifier(config.HAAR_CASCADE_PATH)
        if face_cascade.empty():
            raise IOError(f"Could not load Haar cascade from {config.HAAR_CASCADE_PATH}")
        print("Face detector loaded successfully.")
    except Exception as e:
        print(f"Error loading face detector: {e}")
        return


    detector = EmotionDetector(config.MODEL_ARCHITECTURE_PATH, config.MODEL_WEIGHTS_PATH)
    ui = UIManager(config.EMOJI_FOLDER_PATH)

    # Start video capture from the default webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Webcam started successfully. Press 'q' to quit.")

    last_detected_emotion = "Neutral"

    # Main Application Loop
    while True:
        # Capture a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Warning: Failed to grab frame from webcam.")
            break

        # Flip the frame horizontally for a natural, mirror-like view
        frame = cv2.flip(frame, 1)
        # Convert the frame to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale frame
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40)
        )

        # Process only the first detected face to keep the UI clean
        if len(faces) > 0:
            (x, y, w, h) = faces[0]

            # Draw a green rectangle around the detected face on the original video feed
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Extract the region of interest (ROI) - the face - for prediction
            roi_gray = gray[y:y + h, x:x + w]
            last_detected_emotion = detector.predict_emotion(roi_gray)
        else:
            # If no face is detected, default to "Neutral"
            last_detected_emotion = "Neutral"

        # Use the UI manager to create the final display frame
        ui_frame = ui.create_ui_frame(frame, last_detected_emotion)

        # Display the resulting UI
        ui.display_frame(ui_frame)

        # Check for the 'q' key to exit the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    print("Shutting down application...")
    cap.release()
    cv2.destroyAllWindows()
    print("Cleanup complete. Goodbye!")

if __name__ == '__main__':
    main()