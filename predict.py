from ultralytics import YOLO
import cv2

model = YOLO(r"C:\Users\frequ\OneDrive\Desktop\prog\python\Object Detection\f1dataset\runs\detect\f1_yolo_model_final\weights\best.pt")

results = model.predict(source=r"C:\Users\frequ\OneDrive\Desktop\download.jpg", save=True, conf=0.5)

for result in results:
    annotated_frame = result.plot() 
    cv2.imshow("Prediction", annotated_frame)
    cv2.waitKey(0)

cv2.destroyAllWindows()

