import cv2
import os
 
# ── 1. Open camera ───────────────────────────────────────────
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # Frame width
cam.set(4, 480)  # Frame height
 
# ── 2. Load face detector ────────────────────────────────────
face_detector = cv2.CascadeClassifier('Cascades\haarcascade_frontalface_default.xml')
 
# ── 3. Enter a unique numeric ID for this person ─────────────
# Example: 1 for person one, 2 for person two, etc.
face_id = input('\n Enter user id and press <return>  ==>  ')
 
print('\n [INFO] Initializing face capture. Look at the camera and wait ...')
 
count = 0  # Tracks how many photos have been captured
 
# ── 4. Capture loop ──────────────────────────────────────────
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
 
# ── 5. Cleanup ───────────────────────────────────────────────
print('\n [INFO] Exiting Program and cleanup stuff')
cam.release()
cv2.destroyAllWindows()
