import streamlit as st
import cv2
import mediapipe as mp
import joblib
import numpy as np
import time
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# Load model and label encoder
model = joblib.load("asl_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
mp_hands = mp.solutions.hands

st.title("🧠 Real-Time ASL Interpreter")
st.markdown("Allow webcam access when prompted to begin interpreting ASL signs!")

# ASL Video Processor
class SignLanguageTransformer(VideoTransformerBase):
    def __init__(self):
        self.hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
        self.prev_letter = ""
        self.sentence = ""
        self.last_time = 0
        self.cooldown = 1.0

    def transform(self, frame):
        image = frame.to_ndarray(format="bgr24")
        image = cv2.flip(image, 1)
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        result = self.hands.process(img_rgb)

        current_time = time.time()
        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                landmarks = [coord for lm in hand_landmarks.landmark for coord in (lm.x, lm.y, lm.z)]

                if len(landmarks) == 63:
                    pred = model.predict([landmarks])
                    predicted_letter = label_encoder.inverse_transform(pred)[0]

                    if predicted_letter != self.prev_letter and current_time - self.last_time > self.cooldown:
                        self.sentence += predicted_letter
                        self.prev_letter = predicted_letter
                        self.last_time = current_time

                    cv2.putText(image, f"Letter: {predicted_letter}", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

        cv2.putText(image, f"Sentence: {self.sentence}", (10, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        return image

# Start Stream
webrtc_streamer(
    key="sign",
    video_transformer_factory=SignLanguageTransformer,
    media_stream_constraints={"video": True, "audio": False}
)

if st.button("🔄 Reset Sentence"):
    st.rerun()
