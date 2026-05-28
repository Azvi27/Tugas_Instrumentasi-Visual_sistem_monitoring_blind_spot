import cv2
from ultralytics import YOLO
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time
import json
import os
from urllib.parse import parse_qs, urlparse

# Nama file tempat menyimpan data parameter agar tidak hilang saat mati
CONFIG_FILE = 'konfigurasi.json'

# Data default jika file konfigurasi belum pernah dibuat
DEFAULT_CONFIG = {
    'FOCAL_LENGTH_WIDTH': 356.47,
    'JARAK_BAHAYA': 2.5,
    'LEBAR_RIIL': {
        'person': 0.5,
        'motorcycle': 0.7,
        'car': 1.8,
        'bicycle': 0.6
    }
}

# Load konfigurasi dari file JSON
def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as f:
            return json.load(f)
    else:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(DEFAULT_CONFIG, f, indent=4)
        return DEFAULT_CONFIG

# Simpan konfigurasi baru ke file JSON
def save_config(config_data):
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config_data, f, indent=4)

# Inisialisasi konfigurasi sistem
config = load_config()

# ==========================================
# INISIALISASI HARDWARE & AI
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
latest_detections = {} # Menyimpan data piksel terakhir objek untuk kalibrasi
lock = threading.Lock()

def core_processing():
    global output_frame, latest_detections, config
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        results = model(frame, stream=True, verbose=False)
        temp_detections = {}

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                class_name = model.names[cls]
                
                with lock:
                    lebar_riil_map = config['LEBAR_RIIL']
                
                if class_name in lebar_riil_map:
                    pixel_width = x2 - x1
                    if pixel_width == 0: continue
                    
                    # Simpan data piksel terbaru objek yang terdeteksi untuk menu kalibrasi
                    temp_detections[class_name] = pixel_width
                    
                    # Hitung jarak menggunakan parameter dinamis dari config
                    with lock:
                        f_width = config['FOCAL_LENGTH_WIDTH']
                        jarak_bahaya = config['JARAK_BAHAYA']
                        w_real = lebar_riil_map[class_name]
                        
                    jarak_meter = (w_real * f_width) / pixel_width
                    
                    # Proteksi Titik Tumpu Batas Bawah (Ground Proximity)
                    if y2 > 380 and jarak_meter > jarak_bahaya:
                        jarak_meter = jarak_bahaya - 0.5
                    
                    # Penentuan Alarm
                    if jarak_meter <= jarak_bahaya:
                        warna = (0, 0, 255) # MERAH
                        status = f"CRITICAL! {jarak_meter:.2f} M"
                    else:
                        warna = (0, 255, 0) # HIJAU
                        status = f"CLEAR | {jarak_meter:.2f} M"
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
                    cv2.putText(frame, class_name.upper(), (x1, y1 - 22), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 2)
                    cv2.putText(frame, status, (x1, y1 - 7), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, warna, 2)

        with lock:
            output_frame = frame.copy()
            latest_detections = temp_detections
            
        time.sleep(0.01)

# ==========================================
# SERVER WEB GUI INTERAKTIF
# ==========================================
class DynamicSystemHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global output_frame, config, latest_detections
        parsed_path = urlparse(self.path)
        
        if parsed_path.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            
            with lock:
                f_now = config['FOCAL_LENGTH_WIDTH']
                alert_now = config['JARAK_BAHAYA']
                objek_opsi = "".join([f"<option value='{k}'>{k.upper()} (W_real: {v}m)</option>" for k, v in config['LEBAR_RIIL'].items()])
                deteksi_sekarang = ", ".join([f"{k}: {v}px" for k, v in latest_detections.items()]) if latest_detections else "Tidak ada objek terdeteksi"

            # Render HTML Dashboard + Form Kalibrasi
            html = f"""
            <html>
            <head>
                <title>Sistem Monitoring & Kalibrasi Blind Spot</title>
                <style>
                    body {{ background: #121212; color: white; font-family: 'Segoe UI', sans-serif; margin: 0; padding: 20px; }}
                    .container {{ display: flex; gap: 20px; justify-content: center; wrap: wrap; }}
                    .panel {{ background: #1e1e1e; padding: 20px; border-radius: 8px; border: 1px solid #333; min-width: 300px; }}
                    h2, h3 {{ color: #00ffff; margin-top: 0; }}
                    .live-stream {{ border: 4px solid #00ffff; border-radius: 8px; max-width: 100%; }}
                    label {{ display: block; margin: 10px 0 5px; font-weight: bold; font-size: 14px; }}
                    input, select {{ width: 100%; padding: 8px; border-radius: 4px; border: 1px solid #444; background: #2d2d2d; color: white; box-sizing: border-box; }}
                    button {{ background: #00ffff; color: #121212; border: none; padding: 10px; width: 100%; border-radius: 4px; font-weight: bold; margin-top: 15px; cursor: pointer; }}
                    button:hover {{ background: #00cccc; }}
                    .info-box {{ background: #2a2a2a; padding: 10px; border-radius: 4px; border-left: 4px solid #00ffff; font-size: 13px; margin-bottom: 10px; }}
                </style>
            </head>
            <body>
                <h1 style="text-align:center; color:#00ffff; margin-bottom:30px;">SISTEM INSTRUMENTASI MONITORING BLIND SPOT TRUK</h1>
                <div class="container">
                    <div>
                        <img src="/stream.mjpg" class="live-stream"/>
                        <p style="text-align:center; color:#aaa;">Metode: Integrasi Width-Geometry & Ground-Proximity</p>
                    </div>
                    
                    <div class="panel">
                        <h3>⚙️ PANEL KALIBRASI DINAMIS</h3>
                        <div class="info-box">
                            <strong>Focal Length Saat Ini:</strong> {f_now:.2f} px<br>
                            <strong>Batas Bahwa Alert:</strong> {alert_now} Meter<br>
                            <strong>Terdeteksi Live:</strong> <span style="color:#ff00ff;">{deteksi_sekarang}</span>
                        </div>
                        
                        <form action="/update_cal" method="POST">
                            <label>1. Pilih Objek Acuan Kalibrasi:</label>
                            <select name="target_object">{objek_opsi}</select>
                            
                            <label>2. Jarak Fisik Riil Saat Ini (Meter):</label>
                            <input type="number" step="0.1" name="actual_distance" value="2.0" required>
                            
                            <button type="submit">🎯 Jalankan Kalibrasi & Simpan</button>
                        </form>
                        
                        <hr style="border-color:#333; margin:20px 0;">
                        
                        <h3>⚠️ PENGATURAN AMBANG BATAS</h3>
                        <form action="/update_settings" method="POST">
                            <label>Batas Jarak Bahaya (Meter):</label>
                            <input type="number" step="0.1" name="danger_zone" value="{alert_now}">
                            <button type="submit" style="background:#ffaa00;">💾 Simpan Batas Bahaya</button>
                        </form>
                    </div>
                </div>
            </body>
            </html>
            """
            self.wfile.write(html.encode())
            
        elif parsed_path.path == '/stream.mjpg':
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

    def do_POST(self):
        global config, latest_detections
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length).decode('utf-8')
        params = parse_qs(post_data)
        
        if self.path == '/update_cal':
            target = params['target_object'][0]
            distance = float(params['actual_distance'][0])
            
            with lock:
                # Pastikan objek target sedang terlihat di kamera agar bisa diambil nilai pikselnya
                if target in latest_detections:
                    w_pixel = latest_detections[target]
                    w_real = config['LEBAR_RIIL'][target]
                    
                    # HITUNG FOCAL LENGTH BARU SECARA OTOMATIS
                    new_focal = (distance * w_pixel) / w_real
                    
                    # Update konfigurasi global
                    config['FOCAL_LENGTH_WIDTH'] = new_focal
                    save_config(config)
                    print(f"[KALIBRASI SUKSES] Parameter baru berhasil disimpan! F_width: {new_focal:.2f}")
                else:
                    print(f"[KALIBRASI GAGAL] Objek '{target}' harus terlihat di depan kamera saat tombol diklik!")
                    
        elif self.path == '/update_settings':
            danger_zone = float(params['danger_zone'][0])
            with lock:
                config['JARAK_BAHAYA'] = danger_zone
                save_config(config)
                print(f"[SETTING UPDATED] Jarak bahaya diperbarui menjadi: {danger_zone} M")
                
        # Redirect kembali ke halaman utama setelah submit form
        self.send_response(303)
        self.send_header('Location', '/')
        self.end_headers()

def run_server():
    server = HTTPServer(('0.0.0.0', 5000), DynamicSystemHandler)
    print("\n========================================================")
    print("SISTEM INTEGRASI BLIND SPOT & KALIBRASI INTERAKTIF AKTIF!")
    print("========================================================")
    print("Buka browser Windows Anda di alamat:")
    print("----> http://localhost:5000 <----")
    print("========================================================\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

t = threading.Thread(target=core_processing)
t.daemon = True
t.start()

run_server()
cap.release()