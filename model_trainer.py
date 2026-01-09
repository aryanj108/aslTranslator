import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

class ModelTrainer:
    def __init__(self, csv_file='asl_data/asl_landmarks.csv', model_file='asl_model.pkl', label_file='label_encoder.pkl'):
        self.csv_file = csv_file
        self.model_file = model_file
        self.label_file = label_file

    def train(self):
        print("Training model...")
        data = pd.read_csv(self.csv_file, header=None)
        X = data.iloc[:, :-1]
        y = data.iloc[:, -1]

        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

        clf = RandomForestClassifier(n_estimators=100)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        print(classification_report(y_test, y_pred, target_names=le.classes_))

        joblib.dump(clf, self.model_file)
        joblib.dump(le, self.label_file)
        print("Model trained and saved.")
