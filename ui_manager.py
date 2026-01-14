import cv2
import numpy as np
import os
import config

class UIManager:
    def __init__(self, emoji_folder_path):
        self.emojis = self._load_emojis(emoji_folder_path)
        if not self.emojis:
            print("Warning: No emojis loaded. The emoji panel will be blank.")
            self.emojis['Neutral'] = np.zeros((config.EMOJI_PANEL_HEIGHT, config.EMOJI_PANEL_WIDTH, 3), dtype=np.uint8)

    def _load_emojis(self, folder_path):
        emojis = {}
        try:
            for filename in os.listdir(folder_path):
                emotion_name = os.path.splitext(filename)[0].capitalize()
                path = os.path.join(folder_path, filename)
                emoji_img = cv2.imread(path)
                if emoji_img is not None:
                    emojis[emotion_name] = cv2.resize(emoji_img, (config.EMOJI_PANEL_WIDTH, config.EMOJI_PANEL_HEIGHT))
            print(f" Loaded {len(emojis)} emojis successfully.")
        except Exception as e:
            print(f"Error loading emojis from '{folder_path}': {e}")
        return emojis

    def create_ui_frame(self, video_frame, detected_emotion):
        # 1. Create the black background canvas
        background = np.zeros((config.WINDOW_HEIGHT, config.WINDOW_WIDTH, 3), dtype=np.uint8)

        # 2. Add the main title
        cv2.putText(background, config.WINDOW_NAME, (350, 60), config.FONT, 1.2, config.TITLE_COLOR, 2)

        # 3. Place the video feed onto the left panel
        resized_video = cv2.resize(video_frame, (config.VIDEO_PANEL_WIDTH, config.VIDEO_PANEL_HEIGHT))
        background[config.VIDEO_PANEL_Y:config.VIDEO_PANEL_Y + config.VIDEO_PANEL_HEIGHT,
                   config.VIDEO_PANEL_X:config.VIDEO_PANEL_X + config.VIDEO_PANEL_WIDTH] = resized_video

        # 4. Display the detected emotion text
        cv2.putText(background, detected_emotion, (720, 140), config.FONT, 1.5, config.EMOTION_TEXT_COLOR, 3)

        # 5. Display the corresponding emoji on the right panel
        emoji_img = self.emojis.get(detected_emotion, self.emojis.get('Neutral'))
        background[config.EMOJI_PANEL_Y:config.EMOJI_PANEL_Y + config.EMOJI_PANEL_HEIGHT,
                   config.EMOJI_PANEL_X:config.EMOJI_PANEL_X + config.EMOJI_PANEL_WIDTH] = emoji_img

        # 6. Draw the 'Quit' button
        cv2.rectangle(background, (450, 550), (550, 590), config.QUIT_BUTTON_BG_COLOR, -1)
        cv2.putText(background, "Quit", (475, 578), config.FONT, 0.7, config.QUIT_BUTTON_COLOR, 2)

        return background

    def display_frame(self, frame):
        cv2.imshow(config.WINDOW_NAME, frame)