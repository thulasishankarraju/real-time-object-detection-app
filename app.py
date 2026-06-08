from flask import Flask, render_template, Response
import cv2
import os
from ultralytics import YOLO

# Fix Windows camera backend issue
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

app = Flask(__name__)

# Load YOLO model (better accuracy)
model = YOLO("yolov8s.pt")

# Open webcam (FIXED)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# ⭐ FORCE HD CAMERA (fix blur)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

if not cap.isOpened():
    print("❌ Camera not opening")

def generate_frames():
    while True:
        success, frame = cap.read()

        # FIX EMPTY FRAME ISSUE
        if not success or frame is None:
            continue

        frame = cv2.flip(frame, 1)

        # YOLO detection (stable + accurate)
        results = model.predict(frame, conf=0.3, verbose=False)

        for result in results:
            for box in result.boxes:

                cls_id = int(box.cls[0])
                object_name = model.names[cls_id]

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Label object
                cv2.putText(frame, object_name,
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 255, 0),
                            2)

        # ⭐ HIGH QUALITY IMAGE (fix blur)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
        ret, buffer = cv2.imencode('.jpg', frame, encode_param)

        if not ret:
            continue

        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)