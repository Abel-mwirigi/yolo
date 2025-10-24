from ultralytics import YOLO

# Load the pre-trained YOLOv8n model (the "nano" version is small and fast)
model = YOLO("yolov8n.pt")

# Run inference on an image
results = model("sample_image.jpg", show=True)

# Save annotated results
results[0].save(filename="result.jpg")
