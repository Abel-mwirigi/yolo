from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

# Path to your video
video_path = "sample_video.mp4"

# Run inference on video
results = model(video_path, save=True, show=True)

print("✅ Detection complete! Check the 'runs/detect' folder for the output video.")
