"""
Emotion Recognition using MLP on RAVDESS dataset
Compatible with GitHub Codespaces
"""

# ================================
# STEP 1: Install dependencies
# Run this in terminal first:
# pip install librosa tensorflow scikit-learn numpy
# ================================

import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# ================================
# STEP 2: Dataset path
# Change this to your local RAVDESS folder path
# ================================
dataset_path = "./RAVDESS"  # <-- put your RAVDESS folder here

# ================================
# STEP 3: Emotion map
# ================================
emotion_map = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

# ================================
# STEP 4: Feature extraction
# ================================
def extract_features(file_path, audio=None, sample_rate=None):
    if audio is None:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

    # Fix audio length to exactly 3 seconds
    target_length = sample_rate * 3
    if len(audio) < target_length:
        audio = np.pad(audio, (0, target_length - len(audio)))
    else:
        audio = audio[:target_length]

    # 1. MFCCs mean + std (80 features)
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfccs_mean = np.mean(mfccs.T, axis=0)
    mfccs_std  = np.std(mfccs.T, axis=0)

    # 2. Chroma (12 features)
    chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
    chroma_mean = np.mean(chroma.T, axis=0)

    # 3. Mel spectrogram (128 features)
    mel = librosa.feature.melspectrogram(y=audio, sr=sample_rate)
    mel_mean = np.mean(mel.T, axis=0)

    # 4. Zero crossing rate (1 feature)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y=audio))

    # 5. RMS Energy (1 feature)
    rms = np.mean(librosa.feature.rms(y=audio))

    # Total: 222 features
    features = np.concatenate([mfccs_mean, mfccs_std, chroma_mean, mel_mean, [zcr], [rms]])
    return features

# ================================
# STEP 5: Augmentation functions
# ================================
def add_noise(audio, noise_factor=0.005):
    noise = np.random.randn(len(audio))
    return audio + noise_factor * noise

def time_stretch(audio, rate=0.9):
    return librosa.effects.time_stretch(audio, rate=rate)

def pitch_shift(audio, sample_rate, steps=2):
    return librosa.effects.pitch_shift(audio, sr=sample_rate, n_steps=steps)

def shift_audio(audio, shift_factor=0.1):
    shift = int(len(audio) * shift_factor)
    return np.roll(audio, shift)

# ================================
# STEP 6: Load dataset + augment
# ================================
X = []
y = []

# Check dataset path
if not os.path.exists(dataset_path):
    print(f"❌ Dataset folder NOT found at: {dataset_path}")
    print("👉 Update dataset_path variable at top of this file")
    exit()
else:
    print(f"✅ Dataset folder found: {dataset_path}")

for actor_folder in os.listdir(dataset_path):
    actor_path = os.path.join(dataset_path, actor_folder)

    if os.path.isdir(actor_path):
        for file in os.listdir(actor_path):
            if file.endswith(".wav"):
                parts = file.split("-")
                emotion_code = parts[2]

                if emotion_code not in emotion_map:
                    continue

                emotion_label = emotion_map[emotion_code]
                file_path = os.path.join(actor_path, file)

                try:
                    audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

                    augmented_versions = [
                        audio,
                        add_noise(audio),
                        pitch_shift(audio, sample_rate, steps=2),
                        time_stretch(audio, rate=0.9),
                        shift_audio(audio)
                    ]

                    for aug_audio in augmented_versions:
                        features = extract_features(None, audio=aug_audio, sample_rate=sample_rate)
                        X.append(features)
                        y.append(emotion_label)

                    print(f"✅ Processed: {file} → {emotion_label}")

                except Exception as e:
                    print(f"❌ Error: {file} → {e}")

X = np.array(X)
y = np.array(y)
print(f"\n✅ Total samples    : {X.shape[0]}")
print(f"✅ Feature size     : {X.shape[1]}")
print(f"✅ Emotions found   : {np.unique(y)}")

# ================================
# STEP 7: Encode + Scale + Split
# ================================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
num_classes = len(le.classes_)
print(f"\nNumber of emotions : {num_classes}")
print(f"Emotion classes    : {le.classes_}")

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

y_train = to_categorical(y_train, num_classes=num_classes)
y_test  = to_categorical(y_test,  num_classes=num_classes)

print(f"\nTraining samples   : {X_train.shape[0]}")
print(f"Testing samples    : {X_test.shape[0]}")

# ================================
# STEP 8: Class weights
# ================================
class_weights_array = compute_class_weight(
    'balanced',
    classes=np.unique(y_encoded),
    y=y_encoded
)
class_weight_dict = dict(enumerate(class_weights_array))

# ================================
# STEP 9: Build model
# ================================
model = Sequential()

model.add(Dense(512, input_shape=(X_train.shape[1],), activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(256, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(128, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(64, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(num_classes, activation='softmax'))

model.compile(
    loss='categorical_crossentropy',
    optimizer=Adam(learning_rate=1e-3),
    metrics=['accuracy']
)

model.summary()

# ================================
# STEP 10: Train
# ================================
callbacks = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=32,
    callbacks=callbacks,
    class_weight=class_weight_dict
)

# ================================
# STEP 11: Evaluate
# ================================
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nTest Loss     : {loss:.4f}")
print(f"Test Accuracy : {accuracy * 100:.2f}%")

# ================================
# STEP 12: Save model
# ================================
model.save("emotion_model.h5")
import pickle
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
print("\n✅ Model saved as emotion_model.h5")

# ================================
# STEP 13: Predict function
# ================================
def predict_emotion(file_path):
    features = extract_features(file_path)
    features = scaler.transform(features.reshape(1, -1))  # scale like training data
    prediction = model.predict(features)
    emotion_index = np.argmax(prediction)
    emotion_label = le.classes_[emotion_index]
    confidence = np.max(prediction) * 100
    print(f"\n🎤 Predicted Emotion : {emotion_label}")
    print(f"📊 Confidence        : {confidence:.2f}%")
    return emotion_label

# Example usage:
# predict_emotion("RAVDESS/Actor_01/03-01-06-01-02-01-12.wav")
