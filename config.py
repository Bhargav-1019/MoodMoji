import cv2

# Model & Training Parameters
TRAIN_DIR = 'data/train'
TEST_DIR = 'data/test'
MODEL_SAVE_PATH = 'model/'
IMG_WIDTH, IMG_HEIGHT = 48, 48
BATCH_SIZE = 64
EPOCHS = 60
NUM_CLASSES = 7

# File Paths
MODEL_ARCHITECTURE_PATH = 'model/model.json'
MODEL_WEIGHTS_PATH = 'model/model.weights.h5'
HAAR_CASCADE_PATH = 'haarcascade_frontalface_default.xml'
EMOJI_FOLDER_PATH = 'emojis/'

# Emotion Labels
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# UI and Display Constants
WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 600
WINDOW_NAME = "Photo to Emoji"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Panel dimensions and positions
VIDEO_PANEL_X, VIDEO_PANEL_Y = 30, 100
VIDEO_PANEL_WIDTH, VIDEO_PANEL_HEIGHT = 640, 480

EMOJI_PANEL_X, EMOJI_PANEL_Y = 690, 180
EMOJI_PANEL_WIDTH, EMOJI_PANEL_HEIGHT = 256, 256

# Colors (B, G, R format)
TITLE_COLOR = (255, 255, 255)         # White
EMOTION_TEXT_COLOR = (255, 255, 255)  # White
QUIT_BUTTON_COLOR = (255, 255, 255)   # White
QUIT_BUTTON_BG_COLOR = (20, 20, 200)  # Red