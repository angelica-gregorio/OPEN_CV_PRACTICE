import cv2
import numpy as np
from PIL import Image
import os
 
# ── 1. Path to the dataset folder ────────────────────────────
path = 'dataset'
 
# ── 2. Create the LBPH face recognizer ───────────────────────
recognizer = cv2.face.LBPHFaceRecognizer_create()
 
# ── 3. Load the face detector (needed to crop faces from saved images) ──
detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
 
# ── 4. Function to load all images and their IDs ─────────────
def getImagesAndLabels(path):
    # Build list of all image file paths in the dataset folder
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faceSamples = []
    ids = []
 
    for imagePath in imagePaths:
        # Open image and convert to grayscale
        PIL_img = Image.open(imagePath).convert('L')
        img_numpy = np.array(PIL_img, 'uint8')
 
        # Extract ID from filename: 'dataset/User.1.3.jpg' → id = 1
        id = int(os.path.split(imagePath)[-1].split('.')[1])
 
        # Detect face in the image and add to training list
        faces = detector.detectMultiScale(img_numpy)
        for (x, y, w, h) in faces:
            faceSamples.append(img_numpy[y:y+h, x:x+w])
            ids.append(id)
 
    return faceSamples, ids
 
# ── 5. Train and save ─────────────────────────────────────────
print('\n [INFO] Training faces. It will take a few seconds. Wait ...')
faces, ids = getImagesAndLabels(path)
recognizer.train(faces, np.array(ids))
 
# Save the trained model — use .write() not .save() on Raspberry Pi
recognizer.write('trainer/trainer.yml')
 
print('\n [INFO] {0} faces trained. Exiting Program'.format(len(np.unique(ids))))
