import cv2
from ultralytics import YOLO
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

# 1. Muat model YOLOv8 versi nano
model = YOLO('yolov8n.pt')

# 2. Hubungkan ke kamera USB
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

# Variabel global untuk menyimpan frame terbaru yang sudah diproses AI
output_frame = None
lock = threading.Lock()

# Thread khusus untuk membaca kamera dan memproses AI secara terus-menerus
def capture_and_process():
    global output_frame
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Jalankan deteksi objek YOLOv8
        results = model(frame, stream=True, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                if class_name in ['person', 'motorcycle', 'car', 'bicycle']:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, class_name.upper(), (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Simpan hasil pemrosesan ke variabel global dengan aman (thread-safe)
        with lock:
            output_frame = frame.copy()
            
        time.sleep(0.01) # Beri jeda kecil agar CPU tidak overheat

# Class untuk menangani request dari Web Browser
class StreamingHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global output_frame
        if self.path == '/':
            # Kirim halaman HTML sederhana untuk menampilkan stream video
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(b"<html><head><title>Mata AI - Blind Spot</title></head>")
            self.wfile.write(b"<body style='background:#111; text-align:center; color:white; font-family:sans-serif;'>")
            self.wfile.write(b"<h2>SISTEM REAL-TIME BLIND SPOT TRUK BERBASIS AI</h2>")
            self.wfile.write(b"<img src='/stream.mjpg' style='border:4px solid #333; border-radius:8px;'/>")
            self.wfile.write(b"<p>Status: Live Streaming Aktif (Tanpa Penyimpanan File)</p>")
            self.wfile.write(b"</body></html>")
            
        elif self.path == '/stream.mjpg':
            # Kirim data video stream menggunakan format Multipart MJPEG
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while True:
                with lock:
                    if output_frame is None:
                        continue
                    # Encode frame menjadi format JPEG
                    ret, encoded_jpeg = cv2.imencode('.jpg', output_frame)
                    if not ret:
                        continue
                        
                # Kirim bita gambar ke browser
                self.wfile.write(b'--frame\r\n')
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(encoded_jpeg)))
                self.end_headers()
                self.wfile.write(encoded_jpeg.tobytes())
                self.wfile.write(b'\r\n')
                time.sleep(0.05) # Batasi FPS pengiriman ke browser agar stabil

def run_server():
    server = HTTPServer(('0.0.0.0', 5000), StreamingHandler)
    print("\n========================================================")
    print("SERVER LIVE STREAMING BLIND SPOT AKTIF!")
    print("========================================================")
    print("Buka browser di Windows kamu lalu masuk ke alamat:")
    print("----> http://localhost:5000 <----")
    print("========================================================")
    print("Tekan Ctrl+C di terminal ini untuk mematikan server.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

# Jalankan proses kamera di latar belakang (Background Thread)
t = threading.Thread(target=capture_and_process)
t.daemon = True
t.start()

# Jalankan server web utama
run_server()

# Bersihkan memori saat dimatikan
cap.release()