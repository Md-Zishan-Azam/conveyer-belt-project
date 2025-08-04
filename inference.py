from roboflow import Roboflow
import cv2

rf = Roboflow(api_key="ARxp8rt0l4nur5KY1G5u")
project = rf.workspace("zishan-malik").project("conveyor-belt-damage")
model = project.version(1).model

cap = cv2.VideoCapture("belt_test.mp4")  # Ya 0 for webcam
ret, frame = cap.read()
if ret:
    result = model.predict(frame, confidence=40).json()

    for pred in result['predictions']:
        x, y, w, h = int(pred["x"]), int(pred["y"]), int(pred["width"]), int(pred["height"])
        label = pred["class"]
        confidence = round(pred["confidence"] * 100, 1)

        cv2.rectangle(frame, (x - w//2, y - h//2), (x + w//2, y + h//2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {confidence}%", (x - w//2, y - h//2 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imwrite("roboflow_output.jpg", frame)
    print("✅ Frame saved as roboflow_output.jpg")

cap.release()
