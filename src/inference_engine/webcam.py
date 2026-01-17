
import cv2
from ultralytics import YOLO

class WebcamDetector:
    def __init__(self,model_path):
        print("[INFO] Loading model")
        self.model=YOLO(model_path)

    def start(self):
        cap=cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Camera not accessible")
            return

        while True:
            ret,frame=cap.read()
            if not ret:
                break

            res=self.model(frame)
            out=res[0].plot()
            cv2.imshow("Live Logo Detection",out)

            if cv2.waitKey(1)&0xFF==ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__=="__main__":
    cam=WebcamDetector("models/final/best.pt")
    cam.start()
