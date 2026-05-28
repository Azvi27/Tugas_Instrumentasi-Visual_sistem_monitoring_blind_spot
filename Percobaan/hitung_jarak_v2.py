import cv2
from ultralytics import YOLO
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

# ==========================================
# KONFIGURASI PARAMETER MULTI-OBJEK (METER)
# ==========================================
# Nilai f_width disesuaikan dari kalibrasi (asumsi rasio lensa standar)
FOCAL_LENGTH_WIDTH = 320.0  

LEBAR_RIIL = {
    'person': 0.5,        # Lebar bahu rata-rata
    'motorcycle': 0.7,    # Lebar stang/bodi motor
    'car': 1.8,           # Lebar mobil standar
    'bicycle': 0.6        # Lebar stang sepeda
}

JARAK_BAHAYA = 2.5 
FRAME_HEIGHT = 480 # Batas bawah resolusi Y

# ==========================================
# INISIALISASI
# ==========================================
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Kamera USB gagal dibuka!")
    exit()

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

output_frame = None
lock = threading.Lock()

def pemrosesan_v2():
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
                
                if class_name in LEBAR_RIIL:
                    # ---- SOLUSI 1: ESTIMASI BERDASARKAN LEBAR ----
                    pixel_width = x2 - x1
                    if pixel_width == 0: continue
                    
                    w_real = LEBAR_RIIL[class_name]
                    jarak_meter = (w_real * FOCAL_LENGTH_WIDTH) / pixel_width
                    
                    # ---- SOLUSI 2: PROTEKSI CADANGAN (TITIK TUMPU Y2) ----
                    # Jika koordinat bawah kotak sudah berada di 80% area bawah layar (y2 > 380)
                    # Maka objek tersebut dipastikan sudah sangat dekat dengan bodi truk
                    if y2 > 380 and jarak_meter > JARAK_BAHAYA:
                        # Koreksi jarak secara paksa berdasarkan kedekatan optik bawah
                        jarak_meter = JARAK_BAHAYA - 0.5 
                    
                    # ---- VISUALISASI ALARM ----
                    if jarak_meter <= JARAK_BAHAYA:
                        warna = (0, 0, 255) # MERAH (BAHAYA)
                        status = f"CRITICAL! {jarak_meter:.2f} M"
                    else:
                        warna = (0, 255, 0) # HIJAU (AMAN)
                        status = f"CLEAR | {jarak_meter:.2f} M"
                    
                    # Gambar Bounding Box dan Teks Informasi
                    cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
                    cv2.putText(frame, f"{class_name.upper()}", (x1, y1 - 22), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 2)
                    cv2.putText(frame, status, (x1, y1 - 7), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, warna, 2)

        with lock:
            output_frame = frame.copy()
        time.sleep(0.01)

class AdvancedSystemHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global output_frame
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(b"<html><head><title>Sistem Monitoring Blind Spot v2</title></head>")
            self.wfile.write(b"<body style='background:#111; text-align:center; color:white; font-family:sans-serif;'>")
            self.wfile.write(b"<h2 style='color:#00ffff;'>SISTEM MONITORING MULTI-OBJEK BLIND SPOT V2</h2>")
            self.wfile.write(b"<img src='/stream.mjpg' style='border:4px solid #00ffff; border-radius:8px;'/>")
            self.wfile.write(b"<p>Metode: Integrasi Width-Geometry & Ground-Proximity Protection</p>")
            self.wfile.write(b"</body></html>")
            
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Content-type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            while True:
                with lock:
                    if output_frame is None: continue
                    ret, encoded_jpeg = cv2.imencode('.jpg', output_frame)
                    if not ret: continue
                self.wfile.write(b'--frame\r\n')
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Content-Length', str(len(encoded_jpeg)))
                self.end_headers()
                self.wfile.write(encoded_jpeg.tobytes())
                self.wfile.write(b'\r\n')
                time.sleep(0.05)

def run_server():
    server = HTTPServer(('0.0.0.0', 5000), AdvancedSystemHandler)
    print("\n========================================================")
    print("SISTEM BLIND SPOT V2 AKTIF DI PORT 5000")
    print("========================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

t = threading.Thread(target=pemrosesan_v2)
t.daemon = True
t.start()

run_server()
cap.release()