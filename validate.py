from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    model = YOLO(r"C:\Users\frequ\OneDrive\Desktop\prog\python\Object Detection\f1dataset\runs\detect\f1_yolo_model_final\weights\best.pt")

    metrics = model.val()  
    
    print(metrics)
    

if __name__ == "__main__":
    freeze_support()  
    main()
