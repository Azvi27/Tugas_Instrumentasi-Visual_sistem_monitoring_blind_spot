import cv2
from ultralytics import YOLO
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

# ==========================================
# KONFIGURASI PARAMETER GEOMETRI (HASIL KALIBRASI)
# ==========================================
FOCAL_LENGTH = 356.47  # Nilai f hasil kalibrasi kamu

# Estimasi tinggi riil objek dalam satuan METER (H_real)
TINGGI_RIIL = {
    'person': 1.7,       # Rata-rata tinggi manusia
    'car': 1.5,          # Rata-rata tinggi mobil minibus
    'motorcycle': 1.2,   # Rata-rata tinggi motor + pengendara
    'bicycle': 1.1       # Rata-rata tinggi sepeda + pengendara
}

# Jarak aman minimum blind spot (dalam meter)
JARAK_BAHAYA = 2.5 

# ==========================================
# INISIALISASI SISTEM
# ==========================================
model = YOLO('yolov8n.pt')
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Kamera USB gagal dibuka!")
    exit()

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

output_frame = None
lock = threading.Lock()

def pemrosesan_utama():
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
                
                if class_name in TINGGI_RIIL:
                    # 1. Ambil tinggi piksel objek (h_pixel)
                    pixel_height = y2 - y1
                    
                    # 2. Hitung Estimasi Jarak menggunakan rumus Triangle Similarity
                    h_real = TINGGI_RIIL[class_name]
                    jarak_meter = (h_real * FOCAL_LENGTH) / pixel_height
                    
                    # 3. Tentukan Warna Kotak berdasarkan Jarak (Merah = Bahaya, Hijau = Aman)
                    if jarak_meter <= JARAK_BAHAYA:
                        warna_kotak = (0, 0, 255) # MERAH
                        status_alert = "BAHAYA! TERLALU DEKAT"
                    else:
                        warna_kotak = (0, 255, 0) # HIJAU
                        status_alert = "AMAN"
                    
                    # 4. Gambar Visualisasi pada Frame
                    cv2.rectangle(frame, (x1, y1), (x2, y2), warna_kotak, 2)
                    
                    # Tampilkan Label Nama, Jarak, dan Status Peringatan
                    label = f"{class_name.upper()} | {jarak_meter:.2f} M"
                    cv2.putText(frame, label, (x1, y1 - 25), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna_kotak, 2)
                    cv2.putText(frame, status_alert, (x1, y1 - 8), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, warna_kotak, 2)

        with lock:
            output_frame = frame.copy()
            
        time.sleep(0.01)

class LiveSystemHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global output_frame
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(b"<html><head><title>Sistem Monitoring Blind Spot</title><meta http-equiv='refresh' content='30'></head>")
            self.wfile.write(b"<body style='background:#111; text-align:center; color:white; font-family:sans-serif;'>")
            self.wfile.write(b"<h2 style='color:#00ff00;'>SISTEM MONITORING BLIND SPOT TRUK REAL-TIME</h2>")
            self.wfile.write(b"<img src='/stream.mjpg' style='border:4px solid #333; border-radius:8px;'/>")
            self.wfile.write(b"<p style='font-size:18px;'>Peringatan otomatis aktif jika objek < " + str(JARAK_BAHAYA).encode() + b" Meter</p>")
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
    server = HTTPServer(('0.0.0.0', 5000), LiveSystemHandler)
    print("\n========================================================")
    print("SISTEM ESTIMASI JARAK BLIND SPOT AKTIF (PORT 5000)!")
    print("========================================================")
    print("Buka browser Windows Anda di alamat:")
    print("----> http://localhost:5000 <----")
    print("========================================================")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

t = threading.Thread(target=pemrosesan_utama)
t.daemon = True
t.start()

run_server()
cap.release()