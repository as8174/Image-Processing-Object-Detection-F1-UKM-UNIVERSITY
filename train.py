from ultralytics import YOLO
from multiprocessing import freeze_support

def main():

    model = YOLO("yolov8n.pt")

    results = model.train(
        data=r"C:\Users\frequ\OneDrive\Desktop\prog\python\Object Detection\f1dataset\data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        workers=0,  
        name="f1_yolo_model_final"
    )

if __name__ == "__main__":
    freeze_support()  
    main()
