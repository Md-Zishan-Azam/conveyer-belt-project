import winsound
import cv2
import datetime
import time
import pygame
import csv
import os

# Load beep sound once
pygame.mixer.init()
pygame.mixer.music.load("beep.mp3")

# Load video
cap = cv2.VideoCapture("belt_test.mp4")

# Check if video loaded properly
if not cap.isOpened():
    print("❌ Error: Could not open video file.")
    exit()

# ✅ FPS-based delay (place here once)
fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps)

# 🔥 Delete old 'damage_*.jpg' images
for file in os.listdir():
    if file.startswith("damage_") and file.endswith(".jpg"):
        try:
            os.remove(file)
            print(f"🗑️ Deleted old image: {file}")
        except Exception as e:
            print(f"❌ Failed to delete {file}: {e}")


csv_file = 'crack_log.csv'
# ⚠ Try deleting the file safely if it exists
if os.path.exists(csv_file):
    try:
        os.remove(csv_file)
        print(f"✅ Deleted old: {csv_file}")
    except PermissionError:
        print(f"❌ Cannot delete '{csv_file}'. Please close it if open.")
        exit()

# Recreate fresh CSV
with open(csv_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Timestamp", "Width", "Height", "Image_Name"])


# Timer for delay
last_saved_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break  # End of video

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 300:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, f"Crack: {w}x{h}px", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            current_time = time.time()
            if current_time - last_saved_time > 2:  # saves ~5 times
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"damage_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Saved: {filename}")

                pygame.mixer.music.play()

                with open(csv_file, mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([timestamp, w, h, filename])

                last_saved_time = current_time

    cv2.imshow("Crack Detection", frame)

    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()