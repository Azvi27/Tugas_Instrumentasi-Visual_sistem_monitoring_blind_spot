import cv2
from ultralytics import YOLO
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

# 1. Muat model YOLOv8 versi nano
model = YOLO('yolov8n.pt')

# 2. Hubungkan ke kamera USB (indeks 0)
CAMERA_INDEX = 0
cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"Error: Kamera USB pada indeks {CAMERA_INDEX} gagal dibuka!")
    exit()

# Konfigurasi kamera untuk WSL2
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

output_frame = None
lock = threading.Lock()

# Thread untuk memproses visual tinggi piksel
def objek_ke_piksel():
    global output_frame
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = model(frame, stream=True, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                # Kita fokus ke objek person atau kendaraan untuk sampel kalibrasi
                if class_name in ['person', 'motorcycle', 'car', 'bicycle']:
                    # Hitung tinggi bounding box dalam piksel
                    pixel_height = y2 - y1
                    
                    # Gambar kotak visual
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2) # Merah untuk kalibrasi
                    
                    # Tampilkan info tinggi piksel di layar browser
                    label = f"KALIBRASI {class_name.upper()} | H_pix: {pixel_height}px"
                    cv2.putText(frame, label, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        with lock:
            output_frame = frame.copy()
            
        time.sleep(0.01)

class CalibrationHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global output_frame
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(b"<html><head><title>Mode Kalibrasi Kamera</title></head>")
            self.wfile.write(b"<body style='background:#221111; text-align:center; color:white; font-family:sans-serif;'>")
            self.wfile.write(b"<h2>MODE KALIBRASI GEOMETRI KAMERA</h2>")
            self.wfile.write(b"<img src='/stream.mjpg' style='border:4px solid #f00; border-radius:8px;'/>")
            self.wfile.write(b"<p style='color:#ff8888;'>Silakan berdiri di jarak pasti 2 meter dari kamera, lalu catat angka H_pix yang muncul.</p>")
            self.wfile.write(b"</body></html>")
            
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while True:
                with lock:
                    if output_frame is None:
                        continue
                    ret, encoded_jpeg = cv2.imencode('.jpg', output_frame)
                    if not ret:
                        continue
                self.wfile.write(b'--frame\r\n')
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(encoded_jpeg)))
                self.end_headers()
                self.wfile.write(encoded_jpeg.tobytes())
                self.wfile.write(b'\r\n')
                time.sleep(0.05)

def run_server():
    server = HTTPServer(('0.0.0.0', 5001), CalibrationHandler) # Kita gunakan port 5001 untuk kalibrasi
    print("\n========================================================")
    print("SERVER KALIBRASI KAMERA AKTIF!")
    print("========================================================")
    print("Buka browser di Windows kamu lalu masuk ke alamat:")
    print("----> http://localhost:5001 <----")
    print("========================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

t = threading.Thread(target=objek_ke_piksel)
t.daemon = True
t.start()

run_server()
cap.release()