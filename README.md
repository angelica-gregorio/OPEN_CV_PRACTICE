# 👁️ OpenCV Face Detection & Recognition
### Step-by-Step Student Lab Manual
> Based on the Yalong AI Experiment Manual (Pages 86–101)

---

## ✅ Before You Begin — Checklist

- [ ] Python 3 installed on your system
- [ ] OpenCV installed: `pip install opencv-contrib-python`
- [ ] NumPy installed: `pip install numpy`
- [ ] Pillow installed: `pip install Pillow`
- [ ] Webcam or Raspberry Pi camera connected and working
- [ ] `haarcascade_frontalface_default.xml` available (see below)
- [ ] Folders created: `Photos/`, `dataset/`, `trainer/`, `Cascades/`

### 📥 Getting the Haar Cascade File

Download it from the official OpenCV GitHub:
**https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml**

Or, if OpenCV is already installed, find it automatically:
```python
import cv2
print(cv2.data.haarcascades)  # Prints the folder path
```
Then load it directly in your code:
```python
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
faceCascade = cv2.CascadeClassifier(cascade_path)
```

---

## 📁 Project Folder Structure

```
your_project_folder/
│
├── Cascades/
│   └── haarcascade_frontalface_default.xml   ← download from OpenCV GitHub
│
├── Photos/                                   ← for Part A (static images)
│   ├── 1.jpeg
│   ├── 2.jpeg
│   └── ...
│
├── dataset/                                  ← created by Step 3
│   ├── User.1.1.jpg
│   ├── User.1.2.jpg
│   └── ...
│
├── trainer/                                  ← created by Step 4
│   └── trainer.yml
│
├── 01_face_dataset.py
├── 02_face_training.py
└── 03_face_recognition.py
```

---

## 🔧 Installation

```bash
# Required — install OpenCV with contrib modules (face recognition support)
pip install opencv-contrib-python

# Required — array operations
pip install numpy

# Required — image loading in the training script
pip install Pillow

# Verify installation
python -c "import cv2; print(cv2.__version__)"
```

---

## PART A — Face Detection

> Detect faces in photos and in live video using a Haar Cascade Classifier.

### What is Face Detection?

Face detection **locates** faces in an image and returns the position `(x, y)` and size `(width, height)` of each face as a bounding rectangle. It does **not** identify who the person is — that is covered in Part B.

| | Face Detection | Face Recognition |
|---|---|---|
| **Question answered** | Is there a face here? | Whose face is this? |
| **Output** | Bounding box (x, y, w, h) | Label + confidence score |
| **OpenCV tool** | `CascadeClassifier` | `LBPHFaceRecognizer` |

---

## STEP 1 — Detect Faces in a Photo

This script loads images, converts them to grayscale, runs the face detector, and draws a colored rectangle around each detected face.

### How it works
1. Import `cv2` — the OpenCV library
2. Load the cascade classifier from the `.xml` file
3. Read the image from disk using `cv2.imread()`
4. Convert to grayscale — the detector only works on grayscale images
5. Call `detectMultiScale()` — scans the image and returns face coordinates
6. Loop through results and draw rectangles on the original color image
7. Display result with `cv2.imshow()` and wait for a key press

### Complete Code — `faceDetection_img.py`

```python
import cv2

# ── 1. Load the cascade classifier ──────────────────────────────
# Download from: https://github.com/Itseez/opencv/tree/master/data/haarcascades
# Place the .xml file inside a folder called 'Cascades/'
faceCascade = cv2.CascadeClassifier('Cascades/haarcascade_frontalface_default.xml')

# ── 2. Read images from the Photos/ folder ───────────────────────
img1 = cv2.imread('Photos/1.jpeg')
img2 = cv2.imread('Photos/2.jpeg')
img3 = cv2.imread('Photos/3.jpeg')
img4 = cv2.imread('Photos/6.jpeg')

# ── 3. Convert each image to grayscale ───────────────────────────
imgGray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
imgGray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
imgGray3 = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)
imgGray4 = cv2.cvtColor(img4, cv2.COLOR_BGR2GRAY)

# ── 4. Detect faces in each grayscale image ──────────────────────
# detectMultiScale(image, scaleFactor, minNeighbors)
#   scaleFactor  — zoom between two successive scans (1.1 = 10% steps)
#   minNeighbors — how many overlapping detections needed to confirm a face
#                  higher value = fewer false positives but may miss faces
face1 = faceCascade.detectMultiScale(imgGray1, 1.1, 4)
face2 = faceCascade.detectMultiScale(imgGray2, 1.2, 4)
face3 = faceCascade.detectMultiScale(imgGray3, 1.3, 6)
face4 = faceCascade.detectMultiScale(imgGray4, 1.1, 8)

# ── 5. Draw rectangles around detected faces ─────────────────────
# cv2.rectangle(image, top-left corner, bottom-right corner, color BGR, thickness)
for (x, y, w, h) in face1:
    cv2.rectangle(img1, (x, y), (x+w, y+h), (255, 0, 0), 2)   # Blue

for (x, y, w, h) in face2:
    cv2.rectangle(img2, (x, y), (x+w, y+h), (0, 255, 0), 2)   # Green

for (x, y, w, h) in face3:
    cv2.rectangle(img3, (x, y), (x+w, y+h), (0, 0, 255), 2)   # Red

for (x, y, w, h) in face4:
    cv2.rectangle(img4, (x, y), (x+w, y+h), (245, 148, 15), 2) # Orange

# ── 6. Display all results ────────────────────────────────────────
cv2.imshow('Result1', img1)
cv2.imshow('Result2', img2)
cv2.imshow('Result3', img3)
cv2.imshow('Result4', img4)
cv2.waitKey(0)   # Press any key to close all windows
```

### Parameter Reference

| Parameter | Description |
|---|---|
| `scaleFactor` | How much the image shrinks between scans. `1.1` = 10% steps. Smaller = slower but more accurate. |
| `minNeighbors` | Minimum overlapping detections to confirm a face. Higher = fewer false positives but may miss faces. Default: 3 |
| `(255, 0, 0)` | Rectangle color in BGR (not RGB). Blue=`(255,0,0)`, Green=`(0,255,0)`, Red=`(0,0,255)` |
| `2` | Line thickness in pixels |

> **Note:** Expected output — a window opens for each image with colored rectangles around detected faces. Press any key to close.

> **Tip:** If no faces are detected, try lowering `minNeighbors` (e.g., from `4` to `2`) or `scaleFactor` (e.g., from `1.3` to `1.1`).

---

## STEP 2 — Detect Faces in Real Time (Live Camera)

This script opens your camera, reads frames continuously in a loop, detects faces in each frame, and displays the result live. Press **ESC** to exit.

### Complete Code — `faceDetection.py`

```python
import numpy as np
import cv2

# ── 1. Load the cascade classifier ──────────────────────────────
faceCascade = cv2.CascadeClassifier('Cascades/haarcascade_frontalface_default.xml')

# ── 2. Open the camera ───────────────────────────────────────────
# 0 = default built-in webcam. Use 1 or 2 if you have multiple cameras.
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # Set frame width  (property ID 3)
cap.set(4, 480)  # Set frame height (property ID 4)

# ── 3. Continuous detection loop ─────────────────────────────────
while True:
    ret, img = cap.read()   # Read one frame from the camera
    # img = cv2.flip(img, 1)  # Uncomment to mirror horizontally

    # Convert current frame to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame
    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(20, 20)    # Ignore regions smaller than 20x20 pixels
    )

    # Draw rectangles around all detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray  = gray[y:y+h, x:x+w]   # Face region (grayscale)
        roi_color = img[y:y+h, x:x+w]    # Face region (color)

    # ── 4. Show the frame ─────────────────────────────────────────
    cv2.imshow('video', img)

    # ── 5. Exit when ESC is pressed ───────────────────────────────
    k = cv2.waitKey(30) & 0xff
    if k == 27:
        break

# ── 6. Release resources ─────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
```

> **Tip:** If the camera fails to open, try changing `VideoCapture(0)` to `VideoCapture(1)`. Make sure no other app is using the camera.

---

## PART B — Face Recognition

> Collect face data → Train a model → Recognize people in real time

### The 3-Script Pipeline

| # | Script | What it does |
|---|---|---|
| 1 | `01_face_dataset.py` | Opens the camera, captures 30 face photos per person, saves them to `dataset/` |
| 2 | `02_face_training.py` | Reads all saved photos, trains the LBPH recognizer, saves model to `trainer/trainer.yml` |
| 3 | `03_face_recognition.py` | Loads the trained model, opens camera live, displays recognized name + confidence score |

> ⚠️ **You MUST run the scripts in order.** The recognition script will fail if training has not been done first.

---

## STEP 3 — Collect Face Data (`01_face_dataset.py`)

This script uses the camera to capture 30 grayscale photos of one person's face and saves them to the `dataset/` folder. Run it multiple times with different IDs to register multiple people.

### How it works
1. Asks you to enter a numeric user ID (e.g., `1`, `2`, `3` …)
2. Opens the camera and detects your face in each frame
3. Saves each detected face crop as: `dataset/User.<id>.<count>.jpg`
4. Automatically stops after 30 photos are saved

### Complete Code — `01_face_dataset.py`

```python
import cv2
import os

# ── 1. Open camera ───────────────────────────────────────────────
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # Frame width
cam.set(4, 480)  # Frame height

# ── 2. Load face detector ────────────────────────────────────────
face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# ── 3. Enter a unique numeric ID for this person ─────────────────
# Example: 1 for person one, 2 for person two, etc.
face_id = input('\n Enter user id and press <return>  ==>  ')

print('\n [INFO] Initializing face capture. Look at the camera and wait ...')

count = 0  # Tracks how many photos have been captured

# ── 4. Capture loop ──────────────────────────────────────────────
while True:
    ret, img = cam.read()
    # img = cv2.flip(img, -1)  # Uncomment if camera is mounted upside down

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)
        count += 1

        # Save the face region (grayscale crop) to the dataset folder
        cv2.imwrite(
            'dataset/User.' + str(face_id) + '.' + str(count) + '.jpg',
            gray[y:y+h, x:x+w]
        )

        cv2.imshow('image', img)

    k = cv2.waitKey(100) & 0xff  # 100ms between captures
    if k == 27:                   # ESC to quit early
        break
    elif count >= 30:             # Stop after 30 samples
        break

# ── 5. Cleanup ───────────────────────────────────────────────────
print('\n [INFO] Exiting Program and cleanup stuff')
cam.release()
cv2.destroyAllWindows()
```

> **Note:** The `dataset/` folder must already exist before running this script.

> **Tip:** For better accuracy, vary your position slightly while capturing — look slightly left, right, and tilt your head a little. More variety = better training data.

---

## STEP 4 — Train the Face Recognizer (`02_face_training.py`)

This script reads all face images saved in Step 3, trains an LBPH recognizer on them, and saves the model to `trainer/trainer.yml`.

### How it works
1. Scans all `.jpg` files inside the `dataset/` folder
2. Extracts the numeric user ID from each filename (e.g., `User.2.15.jpg` → ID = `2`)
3. Converts each image to a NumPy array
4. Passes all images and labels into `recognizer.train()`
5. Saves the trained model to `trainer/trainer.yml`

### Complete Code — `02_face_training.py`

```python
import cv2
import numpy as np
from PIL import Image
import os

# ── 1. Path to the dataset folder ────────────────────────────────
path = 'dataset'

# ── 2. Create the LBPH face recognizer ───────────────────────────
recognizer = cv2.face.LBPHFaceRecognizer_create()

# ── 3. Load the face detector ────────────────────────────────────
detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# ── 4. Function to load all images and their IDs ─────────────────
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

# ── 5. Train and save ─────────────────────────────────────────────
print('\n [INFO] Training faces. It will take a few seconds. Wait ...')
faces, ids = getImagesAndLabels(path)
recognizer.train(faces, np.array(ids))

# Save the trained model — use .write() not .save() on Raspberry Pi
recognizer.write('trainer/trainer.yml')

print('\n [INFO] {0} faces trained. Exiting Program'.format(len(np.unique(ids))))
```

> **Note:** The `trainer/` folder must already exist. You should see `[INFO] N faces trained` when it finishes.

---

## STEP 5 — Recognize Faces in Real Time (`03_face_recognition.py`)

This script loads the trained model, opens the camera, and predicts who each detected face belongs to. The name and confidence score are shown on screen.

### Understanding the Confidence Score

| Score Range | Meaning | Result |
|---|---|---|
| `0` | Perfect match | Exactly the same as training image |
| `< 50` | Good match | Accepted — person is recognized |
| `50 – 80` | Borderline | May be accepted depending on threshold |
| `> 80` | Poor match | Rejected — displayed as `unknown` |

### Complete Code — `03_face_recognition.py`

```python
import cv2
import numpy as np
import os

# ── 1. Load the trained LBPH model ───────────────────────────────
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer/trainer.yml')

# ── 2. Load the face detector ─────────────────────────────────────
cascadePath = 'haarcascade_frontalface_default.xml'
faceCascade = cv2.CascadeClassifier(cascadePath)

font = cv2.FONT_HERSHEY_SIMPLEX

# ── 3. Map numeric IDs to names ──────────────────────────────────
# Index 0 is unused. Index 1 = first person registered, etc.
# IMPORTANT: Add one name per registered ID in the correct order.
names = ['None', 'Marcelo', 'Paula', 'Ilza', 'ben', 'W']
#         id=0    id=1       id=2     id=3    id=4   id=5

id = 0  # Current recognized ID

# ── 4. Open the camera ───────────────────────────────────────────
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # Width
cam.set(4, 480)  # Height

# Minimum face size to detect (10% of frame dimensions)
minW = 0.1 * cam.get(3)
minH = 0.1 * cam.get(4)

# ── 5. Recognition loop ───────────────────────────────────────────
while True:
    ret, img = cam.read()
    # img = cv2.flip(img, -1)  # Uncomment if camera is upside down

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(int(minW), int(minH)),
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Predict who this face belongs to
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        # ── 6. Interpret the confidence score ─────────────────────
        if confidence < 100:  # Score < 100 means a match was found
            id = names[id]
            confidence = '  {0}%'.format(round(100 - confidence))
        else:
            id = 'unknown'
            confidence = '  {0}%'.format(round(100 - confidence))

        # Display name above the rectangle
        cv2.putText(img, str(id),         (x+5, y-5),   font, 1, (255,255,255), 2)
        # Display confidence score below the rectangle
        cv2.putText(img, str(confidence), (x+5, y+h-5), font, 1, (255,255,0),  1)

    cv2.imshow('camera', img)

    k = cv2.waitKey(10) & 0xff
    if k == 27:  # ESC to quit
        break

# ── 7. Cleanup ───────────────────────────────────────────────────
print('\n [INFO] Exiting Program and cleanup stuff')
cam.release()
cv2.destroyAllWindows()
```

> **Tip:** Edit the `names` list to match your own registered users. Make sure the list index matches the ID you entered during data collection in Step 3.

---

## 🔧 Troubleshooting

| Problem | Likely Cause | Fix |
|---|---|---|
| No faces detected in photo | `minNeighbors` too high or `scaleFactor` too large | Try `scaleFactor=1.1`, `minNeighbors=2` |
| Too many false detections | `minNeighbors` too low | Increase `minNeighbors` to `6` or `8` |
| Camera won't open | Wrong camera index or in use by another app | Change `VideoCapture(0)` to `VideoCapture(1)` |
| `trainer.yml` not found | Step 4 (`02_face_training.py`) was not run yet | Run `02_face_training.py` first |
| Always shows `unknown` | Too few training samples or poor lighting | Collect 50+ samples, improve lighting, retrain |
| `AttributeError: cv2 has no attribute 'face'` | Wrong OpenCV package installed | Run `pip install opencv-contrib-python` |

---

## 📚 References

- [OpenCV Official Documentation](https://docs.opencv.org)
- [Haar Cascades Repository (GitHub)](https://github.com/Itseez/opencv/tree/master/data/haarcascades)
- [NumPy Documentation](https://numpy.org/doc)
- [Pillow Documentation](https://pillow.readthedocs.io)
- Yalong AI Experiment Manual — Pages 86–101
