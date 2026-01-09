import cv2
import mediapipe as mp
import os
import csv
import time

class DataCollector:
    def __init__(self, data_dir='asl_data', csv_file='asl_landmarks.csv', labels=None, duration_per_letter=8):
        self.data_dir = data_dir
        self.csv_file = os.path.join(self.data_dir, csv_file)
        self.labels = labels if labels else [chr(i) for i in range(65, 91)]  # A-Z
        self.duration_per_letter = duration_per_letter
        os.makedirs(self.data_dir, exist_ok=True)

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

    def normalize_landmarks(self, landmarks):
        base_x, base_y, base_z = landmarks[0], landmarks[1], landmarks[2]
        normalized = [(x - base_x, y - base_y, z - base_z) for x, y, z in zip(landmarks[::3], landmarks[1::3], landmarks[2::3])]
        return [coord for point in normalized for coord in point]

    def collect(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        with self.mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5) as hands, \
             open(self.csv_file, 'w', newline='') as f:

            writer = csv.writer(f)
            # Add header row
            header = [f'x{i}, y{i}, z{i}' for i in range(21)]
            flat_header = [axis for i in range(21) for axis in ['x'+str(i), 'y'+str(i), 'z'+str(i)]]
            writer.writerow(flat_header + ['label', 'timestamp', 'confidence'])

            for label in self.labels:
                print(f"Get ready for letter '{label}'...")
                time.sleep(3)
                start_time = time.time()

                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.flip(frame, 1)
                    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    result = hands.process(img_rgb)

                    elapsed = time.time() - start_time

                    if result.multi_hand_landmarks and result.multi_handedness:
                        confidence = result.multi_handedness[0].classification[0].score
                        if confidence > 0.8 and elapsed > 1:  # Skip first second
                            for hand_landmarks in result.multi_hand_landmarks:
                                self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                                landmarks = []
                                for lm in hand_landmarks.landmark:
                                    landmarks.extend([lm.x, lm.y, lm.z])
                                normalized = self.normalize_landmarks(landmarks)
                                writer.writerow(normalized + [label, round(time.time(), 2), round(confidence, 3)])

                    # Display remaining time
                    cv2.putText(frame, f"Collecting '{label}' - {int(self.duration_per_letter - elapsed)}s left",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                    cv2.imshow('Data Collection', frame)

                    if cv2.waitKey(1) & 0xFF == 27 or elapsed > self.duration_per_letter:
                        break

        cap.release()
        cv2.destroyAllWindows()
        print("Data collection complete.")
