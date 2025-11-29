import cv2
import math
from ultralytics import YOLO
import cvzone

# 1. Load the Pre-trained Model
# 'yolov8n.pt' is the "Nano" version. It is fast and runs on CPU.
# It will download automatically (approx 6MB) the first time you run this.
print("Loading Model...")
model = YOLO('yolov8n.pt') 

# 2. Open the Camera
# Change to 1 if you have an external USB camera
cap = cv2.VideoCapture(0)
cap.set(3, 1280) # Width
cap.set(4, 720)  # Height

# The COCO dataset class names
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"]

while True:
    success, img = cap.read()
    if not success:
        break

    # 3. AI Detection
    # stream=True makes it run faster
    results = model(img, stream=True)

    current_count = 0

    for r in results:
        boxes = r.boxes
        for box in boxes:
            
            # Get Class Name (What is it?)
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            # 4. Filter: Only look for Bottles (or Cups/Wine Glasses)
            if currentClass == "bottle" or currentClass == "cup" or currentClass == "wine glass":
                
                # Confidence Score (How sure is the AI?)
                conf = math.ceil((box.conf[0] * 100)) / 100
                
                # Only count if confidence is > 40%
                if conf > 0.4:
                    current_count += 1
                    
                    # Coordinates for the box
                    x1, y1, x2, y2 = box.xyxy[0]
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Draw Box using cvzone (looks cleaner)
                    # Color: (R, G, B) -> Green
                    w, h = x2 - x1, y2 - y1
                    cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=5, colorR=(0, 255, 0))
                    
                    # specific label
                    cvzone.putTextRect(img, f'{currentClass} {int(conf*100)}%', (max(0, x1), max(35, y1)), scale=1.5, thickness=2, offset=3)

    # 5. Display the Count Dashboard
    # Draw a nice background rectangle for the count
    cv2.rectangle(img, (20, 20), (350, 100), (0, 255, 0), -1) 
    cv2.putText(img, f'Count: {current_count}', (35, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 5)

    # Show the video
    cv2.imshow("Python Bottle Counter", img)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()