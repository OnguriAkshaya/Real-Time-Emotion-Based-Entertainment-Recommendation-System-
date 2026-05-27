#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report


# In[2]:


# Assuming 'fer2013.csv' file
data = pd.read_csv('fer2013 (1).csv')

print("Data Shape:", data.shape)
data.head()


# In[3]:


# Convert pixel strings to numpy arrays
pixels = data['pixels'].tolist()
faces = []

for pixel_sequence in pixels:
    face = np.array([int(pixel) for pixel in pixel_sequence.split()]).reshape(48,48)
    faces.append(face)

faces = np.array(faces)
faces = np.expand_dims(faces, -1)  # (samples, 48, 48, 1)

# Normalize pixel values
faces = faces / 255.0

# Emotion labels
emotions = pd.get_dummies(data['emotion']).values

print("Faces shape:", faces.shape)
print("Emotions shape:", emotions.shape)


# In[4]:


x_train, x_test, y_train, y_test = train_test_split(faces, emotions, test_size=0.2, random_state=42)

print("Training samples:", x_train.shape[0])
print("Testing samples:", x_test.shape[0])


# In[5]:


model = Sequential([
    Conv2D(64, (3,3), activation='relu', input_shape=(48,48,1)),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),
    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),
    Conv2D(256, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),
    Dropout(0.25),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(7, activation='softmax')
])

model.summary()


# In[6]:


model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])


# In[7]:


History = model.fit(x_train, y_train,
                    validation_data=(x_test, y_test),
                    epochs=30,
                    batch_size=64)


# In[10]:


plt.figure(figsize=(14,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train_accuracy')
plt.plot(history.history['val_accuracy'], label='val_accuracy')
plt.legend()
plt.title('Accuracy')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title('Loss')
plt.show()


# In[11]:


# Predict
y_pred = model.predict(x_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Classification Report
print(classification_report(y_true, y_pred_classes))


# In[12]:


model.save('emotion_model.h5')


# In[13]:


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


# In[15]:


emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48,48))
        roi = roi_gray.astype('float')/255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi)
        label = emotion_labels[np.argmax(prediction)]
        confidence = np.max(prediction)*100

        cv2.rectangle(frame, (x,y), (x+w, y+h), (255,0,0), 2)
        cv2.putText(frame, f'{label} ({confidence:.2f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)

    cv2.imshow('Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


# In[16]:


import cv2
import numpy as np
import time
import os
from tensorflow.keras.models import load_model
from playsound import playsound
import threading

# Load the emotion detection model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Emotion-to-song mapping
emotion_songs = {
        'Happy': 'songs/suprise/[iSongs.info] 07 - Asalelaa_30sec.mp3',
        'Angry': 'songs/angry/[iSongs.info] 12 - Sakkubaai_30sec.mp3',
        'Disgust': 'songs/disguise/[iSongs.info] 12 - Sakkubaai_30sec.mp3',
        'Fear': 'songs/fear/[iSongs.info] 10 - Chedhu Nijam_30sec.mp3',
        'Sad': 'songs/sad/[iSongs.info] 07 - Joramochindhi_30sec.mp3',
        'Surprise': 'songs/suprise/[iSongs.info] 07 - Asalelaa_30sec.mp3',
        'Neutral': 'songs/neutrol/[iSongs.info] 09 - Adigaa_30sec.mp3'
    # 'Angry': '',
    # 'Disgust': 'trimmed_songs/[iSongs.info] 12 - Sakkubaai_30sec.mp3',
    # 'Fear': 'trimmed_songs/[iSongs.info] 10 - Chedhu Nijam_30sec.mp3',
    # 'Happy': 'trimmed_songs/[iSongs.info] 07 - Asalelaa_30sec.mp3',
    # 'Sad': 'trimmed_songs/[iSongs.info] 07 - Joramochindhi_30sec.mp3',
    # 'Surprise': 'trimmed_songs/[iSongs.info] 07 - Asalelaa_30sec.mp3',
    # 'Neutral': 'trimmed_songs/[iSongs.info] 09 - Adigaa_30sec.mp3'
}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Function to play sound in background thread
def play_emotion_song(path):
    if os.path.exists(path):
        threading.Thread(target=playsound, args=(path,), daemon=True).start()

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

last_emotion = None
last_played_time = 0
playback_interval = 10  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, 'No face detected', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        current_time = time.time()
        if label in emotion_songs and (label != last_emotion or current_time - last_played_time > playback_interval):
            play_emotion_song(emotion_songs[label])
            print(f"Playing song for: {label}")
            last_emotion = label
            last_played_time = current_time

    cv2.imshow('Emotion Detector with Music', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


# In[19]:


import cv2
import numpy as np
import time
import os
from tensorflow.keras.models import load_model
from playsound import playsound
import threading

# Load the emotion detection model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Emotion-to-song mapping
emotion_songs = {
        'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
        'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
        'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
        'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
        'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
        'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
        'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Function to play sound in background thread
def play_emotion_song(path):
    if os.path.exists(path):
        threading.Thread(target=playsound, args=(path,), daemon=True).start()

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

last_emotion = None
last_played_time = 0
playback_interval = 10  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, 'No face detected', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        current_time = time.time()
        if label in emotion_songs and (current_time - last_played_time > playback_interval or label != last_emotion):
  
            play_emotion_song(emotion_songs[label])
            print(f"Playing song for: {label}")
            last_emotion = label
            last_played_time = current_time

    cv2.imshow('Emotion Detector with Music', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


# In[22]:


get_ipython().system('pip install pygame')


# In[23]:


import cv2
import numpy as np
import time
import os
from tensorflow.keras.models import load_model
import threading
import pygame

# Initialize mixer
pygame.mixer.init()

# Load the emotion detection model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Emotion-to-song mapping
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Helper to play a song and ensure only one plays at a time
def play_song(path):
    if os.path.exists(path):
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

last_emotion = None
last_emotion_time = 0
gap_between_emotions = 60  # seconds

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, 'No face detected', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        current_time = time.time()
        if label != last_emotion and (current_time - last_emotion_time > gap_between_emotions):
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()
            play_song(emotion_songs[label])
            print(f"Playing song for: {label}")
            last_emotion = label
            last_emotion_time = current_time

    cv2.imshow('Emotion Detector with Music', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()


# In[24]:


import cv2
import numpy as np
import time
import os
from tensorflow.keras.models import load_model
import pygame

# Initialize pygame mixer
pygame.mixer.init()

# Load emotion detection model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels and resources
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/happy/happy.jpg',
    'Angry': 'memes/angry/Angry.jpg',
    'Disgust': 'memes/disgust/disgust.jpg',
    'Fear': 'memes/fear/fear.jpg',
    'Sad': 'memes/sad/sad.jpg',
    'Surprise': 'memes/surprise/surprise.jpg',
    'Neutral': 'memes/neutral/neutral.jpg'
}

# Face detection setup
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Play song function
def play_song(path):
    if os.path.exists(path):
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()

# Show meme for 30 seconds
def show_meme(image_path):
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        meme = cv2.resize(meme, (800, 600))  # Resize for better viewing
        start = time.time()
        while time.time() - start < 30:
            cv2.imshow("Meme for your mood", meme)
            if cv2.waitKey(1000) & 0xFF == ord('q'):
                break
        cv2.destroyWindow("Meme for your mood")

# Webcam access
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

last_emotion = None
last_emotion_time = 0
gap_seconds = 60

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, 'No face detected', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        current_time = time.time()
        if label != last_emotion and (current_time - last_emotion_time > gap_seconds):
            print(f"Detected Emotion: {label}")
            # Stop any playing music
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            # Show meme image
            show_meme(emotion_memes[label])

            # Play corresponding song
            play_song(emotion_songs[label])

            last_emotion = label
            last_emotion_time = time.time()

    cv2.imshow('Emotion Detector with Music & Memes', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()


# In[25]:


import cv2
import numpy as np
import time
import os
from tensorflow.keras.models import load_model
import pygame
import threading

# Initialize pygame mixer
pygame.mixer.init()

# Load emotion model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Mapping of emotions to songs and memes
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/Happy.jpg',
    'Angry': 'memes/Angry.jpg',
    'Disgust': 'memes/Disgust.jpg',
    'Fear': 'memes/Fear.jpg',
    'Sad': 'memes/Sad.jpg',
    'Surprise': 'memes/Surprise.jpg',
    'Neutral': 'memes/Neutral.jpg'
}

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Globals
last_emotion = None
last_emotion_time = 0
gap_seconds = 60
meme_window_active = False


# Show meme in separate window for 30 seconds
def show_meme(image_path):
    global meme_window_active
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        meme = cv2.resize(meme, (600, 600))
        meme_window_active = True
        start = time.time()
        while time.time() - start < 30:
            if meme is None:
                break
            cv2.imshow("Meme", meme)
            if cv2.waitKey(1000) & 0xFF == ord('q'):
                break
        meme_window_active = False
        cv2.destroyWindow("Meme")


# Play song
def play_song(path):
    if os.path.exists(path):
        pygame.mixer.music.load(path)
        pygame.mixer.music.play()


# Main loop
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, 'No face detected', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        current_time = time.time()

        # Trigger new emotion logic
        if label != last_emotion and (current_time - last_emotion_time > gap_seconds):
            print(f"Detected Emotion: {label}")
            last_emotion = label
            last_emotion_time = current_time

            # Stop current song
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            # Show meme in another thread so detection continues
            meme_path = emotion_memes.get(label)
            meme_thread = threading.Thread(target=show_meme, args=(meme_path,))
            meme_thread.start()

            # Wait 30 sec for meme, then play song
            def delayed_song_play():
                time.sleep(30)
                play_song(emotion_songs[label])

            threading.Thread(target=delayed_song_play).start()

    # Show main detection window
    cv2.imshow('Emotion Detector - Webcam', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()


# In[28]:


import cv2
import numpy as np
import time
import os
from tensorflow.keras.models import load_model
import pygame

# Initialize pygame mixer with proper settings
pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)

# Load the model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Emotion to song and meme mappings
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/happy/happy.jpg',
    'Angry': 'memes/angry/Angry.jpg',
    'Disgust': 'memes/disgust/disgust.jpg',
    'Fear': 'memes/fear/fear.jpg',
    'Sad': 'memes/sad/sad.jpg',
    'Surprise': 'memes/surprise/surprise.jpg',
    'Neutral': 'memes/neutral/neutral.jpg'
}

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Show meme function
def show_meme(image_path, duration=30):
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        if meme is None:
            print(f"[Error] Cannot load meme image at {image_path}")
            return
        meme = cv2.resize(meme, (600, 600))
        start_time = time.time()
        while time.time() - start_time < duration:
            cv2.imshow("Meme", meme)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyWindow("Meme")
    else:
        print(f"[Error] Meme file not found: {image_path}")

# Play song function
def play_song(path):
    if os.path.exists(path):
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            print(f"[Audio] Playing song: {path}")
            time.sleep(1)  # Give it time to start
        except Exception as e:
            print(f"[Error] Failed to play song: {e}")
    else:
        print(f"[Error] Song file not found: {path}")

# Webcam setup
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

last_emotion = None
last_emotion_time = 0
gap_seconds = 60

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        cv2.putText(frame, 'No face detected', (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype('float32') / 255.0
        roi = np.expand_dims(roi, axis=0)
        roi = np.expand_dims(roi, axis=-1)

        prediction = model.predict(roi, verbose=0)
        label = emotion_labels[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

        current_time = time.time()

        if label != last_emotion and (current_time - last_emotion_time > gap_seconds):
            print(f"\n[Emotion Detected] {label} ({confidence:.2f}%)")
            last_emotion = label
            last_emotion_time = current_time

            # Stop previous music
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            # Show meme
            meme_path = emotion_memes.get(label)
            show_meme(meme_path)

            # Play corresponding song
            song_path = emotion_songs.get(label)
            play_song(song_path)

    # Show main camera feed
    cv2.imshow('Emotion Detection - Webcam', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
pygame.mixer.music.stop()


# In[ ]:


import cv2
import numpy as np
import time
import os
from collections import Counter
from tensorflow.keras.models import load_model
import pygame

# Initialize pygame mixer
pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)

# Load the emotion detection model
model = load_model('emotion_model.h5', compile=False)

# Labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Song and meme paths
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/happy/happy.jpg',
    'Angry': 'memes/angry/Angry.jpg',
    'Disgust': 'memes/disgust/disgust.jpg',
    'Fear': 'memes/fear/fear.jpg',
    'Sad': 'memes/sad/sad.jpg',
    'Surprise': 'memes/surprise/surprise.jpg',
    'Neutral': 'memes/neutral/neutral.jpg'
}

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Meme display
def show_meme(image_path, duration=20):
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        if meme is None:
            print(f"[Error] Cannot load meme image at {image_path}")
            return
        meme = cv2.resize(meme, (600, 600))
        start_time = time.time()
        while time.time() - start_time < duration:
            cv2.imshow("Meme", meme)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyWindow("Meme")
    else:
        print(f"[Error] Meme file not found: {image_path}")

# Song playback
def play_song(path):
    if os.path.exists(path):
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            print(f"[Audio] Playing: {path}")
            # Don't block main loop
        except Exception as e:
            print(f"[Error] Failed to play song: {e}")
    else:
        print(f"[Error] Song not found: {path}")

# Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

try:
    while True:
        detected_emotions = []
        detection_start_time = time.time()

        print("[INFO] Starting 20s emotion detection...")
        # Detect emotion for 20 seconds
        while time.time() - detection_start_time < 20:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi = roi_gray.astype('float32') / 255.0
                roi = np.expand_dims(roi, axis=0)
                roi = np.expand_dims(roi, axis=-1)

                prediction = model.predict(roi, verbose=0)
                label = emotion_labels[np.argmax(prediction)]
                detected_emotions.append(label)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, f'{label}', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

            cv2.imshow('Emotion Detection - Webcam', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt

        # Get dominant emotion
        if detected_emotions:
            emotion_counts = Counter(detected_emotions)
            dominant_emotion = emotion_counts.most_common(1)[0][0]
            print(f"[RESULT] Dominant emotion: {dominant_emotion}")

            # Stop previous music if any
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            # Show meme
            meme_path = emotion_memes.get(dominant_emotion)
            show_meme(meme_path, duration=20)

            # Play song
            song_path = emotion_songs.get(dominant_emotion)
            play_song(song_path)

        else:
            print("[INFO] No emotion detected. Skipping this cycle.")

        # Wait before repeating
        print("[INFO] Waiting 60s before next detection...")
        time.sleep(60)

except KeyboardInterrupt:
    print("\n[EXIT] Interrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()


# In[34]:


import cv2
import numpy as np
import time
import os
from collections import Counter
from tensorflow.keras.models import load_model
import pygame

# Initialize pygame mixer
pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)

# Load model
model = load_model('emotion_model.h5', compile=False)

# Labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Songs and memes
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/happy/happy.jpg',
    'Angry': 'memes/angry/Angry.jpg',
    'Disgust': 'memes/disgust/disgust.jpg',
    'Fear': 'memes/fear/fear.jpg',
    'Sad': 'memes/sad/sad.jpg',
    'Surprise': 'memes/surprise/surprise.jpg',
    'Neutral': 'memes/neutral/neutral.jpg'
}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Show meme
def show_meme(image_path, duration=5):
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        if meme is None:
            print(f"[Error] Cannot load meme at {image_path}")
            return
        meme = cv2.resize(meme, (600, 600))
        start_time = time.time()
        while time.time() - start_time < duration:
            cv2.imshow("Meme", meme)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyWindow("Meme")
    else:
        print(f"[Error] Meme not found: {image_path}")

# Play song
def play_song(path):
    if os.path.exists(path):
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            print(f"[Audio] Playing: {path}")
        except Exception as e:
            print(f"[Error] Song play failed: {e}")
    else:
        print(f"[Error] Song not found: {path}")

# Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Webcam not accessible.")
    exit()

try:
    while True:
        detected_emotions = []
        detection_start_time = time.time()
        print("[INFO] Detecting emotion for 3s...")

        while time.time() - detection_start_time < 3:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi = roi_gray.astype('float32') / 255.0
                roi = np.expand_dims(roi, axis=0)
                roi = np.expand_dims(roi, axis=-1)

                prediction = model.predict(roi, verbose=0)
                label = emotion_labels[np.argmax(prediction)]
                detected_emotions.append(label)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, f'{label}', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

            cv2.imshow('Emotion Detection - Webcam', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt

        if detected_emotions:
            emotion_counts = Counter(detected_emotions)
            dominant_emotion = emotion_counts.most_common(1)[0][0]
            print(f"[RESULT] Detected: {dominant_emotion}")

            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            meme_path = emotion_memes.get(dominant_emotion)
            show_meme(meme_path, duration=5)

            song_path = emotion_songs.get(dominant_emotion)
            play_song(song_path)
        else:
            print("[INFO] No emotion detected.")

        print("[INFO] Waiting 60s before next detection...")
        time.sleep(60)

except KeyboardInterrupt:
    print("\n[EXIT] Interrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()


# In[ ]:


import cv2
import numpy as np
import time
import os
from collections import Counter
from tensorflow.keras.models import load_model
import pygame

# Initialize pygame mixer
pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)

# Load model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Songs and memes
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/happy/happy.jpg',
    'Angry': 'memes/angry/Angry.jpg',
    'Disgust': 'memes/disgust/disgust.jpg',
    'Fear': 'memes/fear/fear.jpg',
    'Sad': 'memes/sad/sad.jpg',
    'Surprise': 'memes/surprise/surprise.jpg',
    'Neutral': 'memes/neutral/neutral.jpg'
}

# Videos for each emotion
emotion_videos = {
    'Happy': 'vedios/sad/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Angry': 'vedios/sad/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Disgust': 'vedios/sad/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Fear': 'vedios/sad/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Sad': 'vedios/sad/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Surprise': 'vedios/sad/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Neutral': 'vedios/sad/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4'
}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Show meme
def show_meme(image_path, duration=5):
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        if meme is None:
            print(f"[Error] Cannot load meme at {image_path}")
            return
        meme = cv2.resize(meme, (600, 600))
        start_time = time.time()
        while time.time() - start_time < duration:
            cv2.imshow("Meme", meme)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyWindow("Meme")
    else:
        print(f"[Error] Meme not found: {image_path}")

# Play song
def play_song(path):
    if os.path.exists(path):
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            print(f"[Audio] Playing: {path}")
        except Exception as e:
            print(f"[Error] Song play failed: {e}")
    else:
        print(f"[Error] Song not found: {path}")

# Play video (10 seconds)
def play_emotion_video(video_path, duration=10):
    if os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[Error] Cannot open video: {video_path}")
            return

        start_time = time.time()
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (640, 480))
            cv2.imshow("Emotion Video", frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyWindow("Emotion Video")
    else:
        print(f"[Error] Video not found: {video_path}")

# Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Webcam not accessible.")
    exit()

try:
    while True:
        detected_emotions = []
        detection_start_time = time.time()
        print("[INFO] Detecting emotion for 3s...")

        while time.time() - detection_start_time < 3:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi = roi_gray.astype('float32') / 255.0
                roi = np.expand_dims(roi, axis=0)
                roi = np.expand_dims(roi, axis=-1)

                prediction = model.predict(roi, verbose=0)
                label = emotion_labels[np.argmax(prediction)]
                detected_emotions.append(label)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, f'{label}', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

            cv2.imshow('Emotion Detection - Webcam', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt

        if detected_emotions:
            emotion_counts = Counter(detected_emotions)
            dominant_emotion = emotion_counts.most_common(1)[0][0]
            print(f"[RESULT] Detected: {dominant_emotion}")

            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            meme_path = emotion_memes.get(dominant_emotion)
            show_meme(meme_path, duration=5)

            video_path = emotion_videos.get(dominant_emotion)
            play_emotion_video(video_path, duration=10)

            song_path = emotion_songs.get(dominant_emotion)
            play_song(song_path)
        else:
            print("[INFO] No emotion detected.")

        print("[INFO] Waiting 60s before next detection...")
        time.sleep(60)

except KeyboardInterrupt:
    print("\n[EXIT] Interrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()


# In[ ]:


import cv2
import numpy as np
import time
import os
from collections import Counter
from tensorflow.keras.models import load_model
import pygame

# Initialize pygame mixer
pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)

# Load model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Songs and memes
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/happy/happy.jpg',
    'Angry': 'memes/angry/Angry.jpg',
    'Disgust': 'memes/disgust/disgust.jpg',
    'Fear': 'memes/fear/fear.jpg',
    'Sad': 'memes/sad/sad.jpg',
    'Surprise': 'memes/surprise/surprise.jpg',
    'Neutral': 'memes/neutral/neutral.jpg'
}

emotion_videos = {
    'Happy': 'videos/happy/comedy.mp4',
    'Angry': 'videos/angry/angry_comedy.mp4',
    'Disgust': 'videos/disgust/disgust_clip.mp4',
    'Fear': 'videos/fear/fear_clip.mp4',
    'Sad': 'videos/sad/sad_comedy.mp4',
    'Surprise': 'videos/surprise/surprise_clip.mp4',
    'Neutral': 'videos/neutral/neutral_clip.mp4'
}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def show_meme(image_path, duration=5):
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        if meme is None:
            print(f"[Error] Cannot load meme at {image_path}")
            return
        meme = cv2.resize(meme, (600, 600))
        start_time = time.time()
        while time.time() - start_time < duration:
            cv2.imshow("Meme", meme)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyWindow("Meme")
    else:
        print(f"[Error] Meme not found: {image_path}")

def play_song(path):
    if os.path.exists(path):
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            print(f"[Audio] Playing: {path}")
        except Exception as e:
            print(f"[Error] Song play failed: {e}")
    else:
        print(f"[Error] Song not found: {path}")

def play_emotion_video(video_path, duration=10):
    if os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[Error] Cannot open video: {video_path}")
            return

        start_time = time.time()
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (640, 480))
            cv2.imshow("Emotion Video", frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyWindow("Emotion Video")
    else:
        print(f"[Error] Video not found: {video_path}")

# Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Webcam not accessible.")
    exit()

try:
    while True:
        detected_emotions = []
        confidences = []
        detection_start_time = time.time()
        print("[INFO] Detecting emotion for 3s...")

        while time.time() - detection_start_time < 3:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi = roi_gray.astype('float32') / 255.0
                roi = np.expand_dims(roi, axis=0)
                roi = np.expand_dims(roi, axis=-1)

                prediction = model.predict(roi, verbose=0)[0]
                max_index = np.argmax(prediction)
                label = emotion_labels[max_index]
                confidence = prediction[max_index] * 100

                detected_emotions.append(label)
                confidences.append(confidence)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

            cv2.imshow('Emotion Detection - Webcam', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt

        if detected_emotions:
            emotion_counts = Counter(detected_emotions)
            dominant_emotion = emotion_counts.most_common(1)[0][0]

            # Average confidence for that emotion
            avg_confidence = np.mean([conf for em, conf in zip(detected_emotions, confidences) if em == dominant_emotion])

            print(f"[RESULT] Emotion: {dominant_emotion}, Confidence: {avg_confidence:.2f}%")

            # Stop any previous song
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            meme_path = emotion_memes.get(dominant_emotion)
            video_path = emotion_videos.get(dominant_emotion)
            song_path = emotion_songs.get(dominant_emotion)

            if avg_confidence > 80:
                # High confidence: video → meme → song
                play_emotion_video(video_path, duration=10)
                show_meme(meme_path, duration=5)
            else:
                # Low confidence: meme → video → song
                show_meme(meme_path, duration=5)
                play_emotion_video(video_path, duration=10)

            play_song(song_path)

        else:
            print("[INFO] No emotion detected.")

        print("[INFO] Waiting 60s before next detection...")
        time.sleep(60)

except KeyboardInterrupt:
    print("\n[EXIT] Interrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()


# In[4]:


import cv2
import numpy as np
import time
import os
from collections import Counter
from tensorflow.keras.models import load_model
import pygame

# Initialize pygame mixer
pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)

# Load model
model = load_model('emotion_model.h5', compile=False)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Songs, memes, and videos for each emotion
emotion_songs = {
    'Happy': 'songs/happy/Aha_Allari_Allari_trimmed.mp3',
    'Angry': 'songs/Angry/Swing_Zara_trimmed.mp3',
    'Disgust': 'songs/Disgust/Mehabooba_trimmed.mp3',
    'Fear': 'songs/fear/Mehabooba-MassTamilan.so.mp3',
    'Sad': 'songs/sad/Saahore_Baahubali_trimmed.mp3',
    'Surprise': 'songs/Surprise/Aha_Allari_Allari_trimmed.mp3',
    'Neutral': 'songs/Neutral/Mehabooba_trimmed.mp3'
}

emotion_memes = {
    'Happy': 'memes/happy/happy.jpg',
    'Angry': 'memes/angry/Angry.jpg',
    'Disgust': 'memes/disgust/disgust.jpg',
    'Fear': 'memes/fear/fear.jpg',
    'Sad': 'memes/sad/sad.jpg',
    'Surprise': 'memes/surprise/surprise.jpg',
    'Neutral': 'memes/neutral/neutral.jpg'
}

emotion_videos = {
    'Happy': 'vedios/angry/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Angry': 'vedios/angry/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Disgust': 'vedios/angry/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Fear': 'vedios/angry/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Sad': 'vedios/angry/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Surprise': 'vedios/angry/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4',
    'Neutral': 'vedios/angry/WhatsApp Video 2025-05-03 at 9.37.02 PM.mp4'
}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Show meme
def show_meme(image_path, duration=5):
    if os.path.exists(image_path):
        meme = cv2.imread(image_path)
        if meme is None:
            print(f"[Error] Cannot load meme at {image_path}")
            return
        meme = cv2.resize(meme, (600, 600))
        start_time = time.time()
        while time.time() - start_time < duration:
            cv2.imshow("Meme", meme)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cv2.destroyWindow("Meme")
    else:
        print(f"[Error] Meme not found: {image_path}")

# Play song
def play_song(path):
    if os.path.exists(path):
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.play()
            print(f"[Audio] Playing: {path}")
        except Exception as e:
            print(f"[Error] Song play failed: {e}")
    else:
        print(f"[Error] Song not found: {path}")

# Play video
def play_emotion_video(video_path, duration=10):
    if os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[Error] Cannot open video: {video_path}")
            return
        start_time = time.time()
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (640, 480))
            cv2.imshow("Emotion Video", frame)
            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        cap.release()
        cv2.destroyWindow("Emotion Video")
    else:
        print(f"[Error] Video not found: {video_path}")

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Webcam not accessible.")
    exit()

try:
    while True:
        detected_emotions = []
        confidences = []
        detection_start_time = time.time()
        print("[INFO] Detecting emotion for 3s...")

        while time.time() - detection_start_time < 3:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi = roi_gray.astype('float32') / 255.0
                roi = np.expand_dims(roi, axis=0)
                roi = np.expand_dims(roi, axis=-1)

                prediction = model.predict(roi, verbose=0)[0]
                max_index = np.argmax(prediction)
                label = emotion_labels[max_index]
                confidence = prediction[max_index] * 100

                detected_emotions.append(label)
                confidences.append(confidence)

                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, f'{label} ({confidence:.1f}%)', (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

            cv2.imshow('Emotion Detection - Webcam', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt

        if detected_emotions:
            emotion_counts = Counter(detected_emotions)
            dominant_emotion = emotion_counts.most_common(1)[0][0]
            avg_confidence = np.mean([conf for em, conf in zip(detected_emotions, confidences) if em == dominant_emotion])

            print(f"[RESULT] Dominant Emotion: {dominant_emotion}, Confidence: {avg_confidence:.2f}%")

            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()

            meme_path = emotion_memes.get(dominant_emotion)
            video_path = emotion_videos.get(dominant_emotion)
            song_path = emotion_songs.get(dominant_emotion)

            # ----- Custom logic block -----
            if dominant_emotion == "Sad":
                play_emotion_video(video_path, duration=10)
                play_song(song_path)
            elif dominant_emotion == "Happy":
                # play_song(song_path)
                play_emotion_video(video_path, duration=10)
                play_song(song_path)
            elif dominant_emotion == "Surprise":
                show_meme(meme_path, duration=5)
                play_emotion_video(video_path, duration=10)
                play_song(song_path)
            else:
                # Default: meme → video → song
                show_meme(meme_path, duration=5)
                play_emotion_video(video_path, duration=10)
                play_song(song_path)

        else:
            print("[INFO] No emotion detected.")

        print("[INFO] Waiting  before next detection...")
        time.sleep(30)

except KeyboardInterrupt:
    print("\n[EXIT] Interrupted by user.")

finally:
    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.music.stop()


# In[ ]:




