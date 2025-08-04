from roboflow import Roboflow
import cv2
import datetime
import time
import pygame
import csv
import os

# 🔐 API Key
rf = Roboflow(api_key="ARxp8rt0l4nur5KY1G5u")
project = rf.workspace("zishan-malik").project("conveyor-belt-damage")
model = project.version(1).model

# 🔊 Load beep once
pygame.mixer.init()
pygame.mixer.music.load("beep.mp3")

# 🎥 Load video or webcam
cap = cv2.VideoCapture("belt_test.mp4")  # use 0 for webcam

# 🧹 Delete old images
for file in os.listdir():
    if file.startswith("damage_") and file.endswith(".jpg"):
        os.remove(file)

# 🧹 Delete old CSV
csv_file = "conveyor_log.csv"
if os.path.exists(csv_file):
    os.remove(csv_file)

# ✍️ Create fresh CSV
with open(csv_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Timestamp", "Label", "Confidence", "X", "Y", "Width", "Height", "Image"])

# 🕒 Timer for saving
last_saved = time.time()

frame_skip = 5  # Process every 5th frame
frame_id = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1
    if frame_id % frame_skip != 0:
        continue


    # 🧠 Predict
    result = model.predict(frame, confidence=40).json()

    for pred in result['predictions']:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["width"])
        h = int(pred["height"])
        label = pred["class"]
        confidence = round(pred["confidence"] * 100, 1)

        # 📦 Draw bounding box
        cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {confidence}%", (x - w//2, y - h//2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # ⏱ Save after 2s
        now = time.time()
        if now - last_saved > 2:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            img_name = f"damage_{timestamp}.jpg"
            cv2.imwrite(img_name, frame)

            # 🔊 Beep
            pygame.mixer.music.play()

            # 🧾 Log
            with open(csv_file, mode='a', newline='') as file:
                writer = csv.writer(file)
                writer.writerow([timestamp, label, confidence, x, y, w, h, img_name])

            print(f"📸 Saved: {img_name} | {label} {confidence}% at ({x},{y}) {w}x{h}")
            last_saved = now

    # 🖼 Show (if GUI works, optional)
    # cv2.imshow("Belt Damage Detection", frame)
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break

cap.release()
cv2.destroyAllWindows()