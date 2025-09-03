from ultralytics import YOLO
import cv2
import cvzone
import math

# Open webcam
cap = cv2.VideoCapture(0)  # 0 = default camera

# Load YOLO model
model = YOLO("ppe.pt")

# Class names from your model
classNames = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 
              'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle']

# Define PPE items to check
required_ppe = ['Hardhat', 'Mask', 'Safety Vest']

while True:
    success, img = cap.read()
    if not success or img is None:
        print("⚠️ Failed to grab frame from webcam")
        break

    results = model(img, stream=True)

    # Keep track of PPE status for each person
    people_ppe_status = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            # Draw bounding box and label
            if conf > 0.5:
                if currentClass in ['NO-Hardhat', 'NO-Safety Vest', 'NO-Mask']:
                    myColor = (0, 0, 255)  # Red
                elif currentClass in ['Hardhat', 'Safety Vest', 'Mask']:
                    myColor = (0, 255, 0)  # Green
                else:
                    myColor = (255, 0, 0)  # Blue

                cvzone.putTextRect(img, f'{currentClass} {conf}',
                                   (max(0, x1), max(35, y1)),
                                   scale=1, thickness=1,
                                   colorB=myColor, colorT=(255, 255, 255),
                                   colorR=myColor, offset=5)

                cv2.rectangle(img, (x1, y1), (x2, y2), myColor, 3)

                # Track PPE for each person
                if currentClass in required_ppe or currentClass.startswith("NO-"):
                    # Find if this person box is already tracked
                    person_found = False
                    for person in people_ppe_status:
                        px1, py1, px2, py2 = person['box']
                        # If bounding boxes overlap, consider same person
                        if (x1 < px2 and x2 > px1 and y1 < py2 and y2 > py1):
                            person['ppe'].append(currentClass)
                            person_found = True
                            break
                    if not person_found and 'Person' in classNames:
                        people_ppe_status.append({'box': (x1, y1, x2, y2), 'ppe': [currentClass]})

    # Check PPE compliance
    for person in people_ppe_status:
        person_box = person['box']
        worn = person['ppe']
        compliance = all(ppe in worn for ppe in required_ppe)
        status_text = "FULL PPE ✅" if compliance else "MISSING PPE ❌"
        color = (0, 255, 0) if compliance else (0, 0, 255)
        x1, y1, x2, y2 = person_box
        cvzone.putTextRect(img, status_text, (x1, y2 + 10),
                           scale=1, thickness=1,
                           colorB=color, colorT=(255, 255, 255),
                           colorR=color, offset=5)

    # Display image
    cv2.imshow("Webcam PPE Detection", img)

    # Quit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
