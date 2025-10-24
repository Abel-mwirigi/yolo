from ultralytics import YOLO
import cv2
import pyttsx3

# Initialize YOLO model
model = YOLO("yolov8n.pt")  # lightweight model for realtime
engine = pyttsx3.init()

# Start webcam
cap = cv2.VideoCapture(0)
spoken = set()  # to avoid repeating same objects every frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLO detection
    results = model(frame)
    labels = [model.names[int(cls)] for cls in results[0].boxes.cls]

    # Speak new objects
    for label in set(labels):
        if label not in spoken:
            print(f"Detected: {label}")
            engine.say(f"I see a {label}")
            engine.runAndWait()
            spoken.add(label)

    # Display
    annotated_frame = results[0].plot()
    cv2.imshow("YOLO Realtime Vision", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
