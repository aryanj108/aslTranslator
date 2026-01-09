import numpy as np
import joblib
from tensorflow.keras.models import load_model

MODEL_PATH = 'models/asl_model_nn.h5'
ENCODER_PATH = 'label_encoder.pkl'

class ASLInterpreter:
    def __init__(self, model_path=MODEL_PATH, encoder_path=ENCODER_PATH):
        self.model = load_model(model_path)
        self.label_encoder = joblib.load(encoder_path)

    def predict_letter(self, landmarks_array):
        """
        Predicts the ASL letter for a single frame.
        :param landmarks_array: shape (num_features,), 1D numpy array of hand landmarks
        :return: predicted letter
        """
        landmarks_array = np.expand_dims(landmarks_array, axis=0)  # reshape to (1, num_features)
        prediction = self.model.predict(landmarks_array, verbose=0)
        predicted_class = np.argmax(prediction)
        predicted_letter = self.label_encoder.inverse_transform([predicted_class])[0]
        return predicted_letter

    def predict_sentence(self, sequence):
        """
        Predict a full sentence from a sequence of frames.
        :param sequence: list or array of shape (num_frames, num_features)
        :return: predicted sentence as a string
        """
        return ''.join([self.predict_letter(frame) for frame in sequence])


if __name__ == '__main__':
    interpreter = ASLInterpreter()

    # Example test input: simulate a sequence of ASL letters
    # Each row is a frame representing a single hand gesture (dummy data)
    example_input = np.random.rand(5, 42)  # Replace 42 with actual number of features per frame

    sentence = interpreter.predict_sentence(example_input)
    print("Predicted Sentence:", sentence)
