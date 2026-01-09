import cv2
import mediapipe as mp
import time
import joblib

class Interpreter:
    def __init__(self, model_file='asl_model.pkl', label_file='label_encoder.pkl', letter_cooldown=1.0):
        self.model_file = model_file
        self.label_file = label_file
        self.letter_cooldown = letter_cooldown  # seconds cooldown between letters

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        self.model = joblib.load(self.model_file)
        self.label_encoder = joblib.load(self.label_file)

    def run(self):
        print("Starting real-time ASL interpreter...")
        cap = cv2.VideoCapture(0)
        sentence = ''
        prev_letter = ''
        last_time = 0

        with self.mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5) as hands:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = hands.process(img_rgb)

                predicted_letter = ''

                if result.multi_hand_landmarks:
                    for hand_landmarks in result.multi_hand_landmarks:
                        self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                        landmarks = []
                        for lm in hand_landmarks.landmark:
                            landmarks.extend([lm.x, lm.y, lm.z])

                        pred = self.model.predict([landmarks])
                        predicted_letter = self.label_encoder.inverse_transform(pred)[0]
                        cv2.putText(frame, f'Letter: {predicted_letter}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0,255,0), 3)

                current_time = time.time()
                if predicted_letter and predicted_letter != prev_letter and current_time - last_time > self.letter_cooldown:
                    sentence += predicted_letter
                    last_time = current_time
                    prev_letter = predicted_letter

                cv2.putText(frame, f'Sentence: {sentence}', (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,0), 2)
                cv2.putText(frame, 'Press SPACE to reset, ESC to exit', (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

                cv2.imshow('ASL Interpreter', frame)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    break
                elif key == 32:  # SPACE
                    sentence = ''
                    prev_letter = ''
                    print("Sentence reset.")

        cap.release()
        cv2.destroyAllWindows()
