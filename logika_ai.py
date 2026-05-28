import cv2
import json
import os
from ultralytics import YOLO

class BlindSpotSystem:
    def __init__(self):
        self.model = YOLO('yolov8n.pt')
        self.config_file = 'konfigurasi.json'
        
        # Tambahkan parameter PIXEL_Y2_BATAS ke dalam default config
        self.default_config = {
            'FOCAL_LENGTH_WIDTH': 356.47,
            'PIXEL_Y2_BATAS': 380, # Nilai default awal untuk batas bawah ground
            'JARAK_BAHAYA': 2.5,
            'LEBAR_RIIL': {'person': 0.5, 'motorcycle': 0.7, 'car': 1.8, 'bicycle': 0.6}
        }
        self.config = self.load_config()
        self.latest_objects = {} # Menyimpan data {class_name: (pixel_width, y2_coordinate)}
        
        # Setup Kamera USB
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def load_config(self):
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r') as f:
                return json.load(f)
        with open(self.config_file, 'w') as f:
            json.dump(self.default_config, f, indent=4)
        return self.default_config

    def save_config(self):
        with open(self.config_file, 'w') as f:
            json.dump(self.config, f, indent=4)

    def hitung_kalibrasi_baru(self, target, jarak_fisik):
        if target in self.latest_objects:
            w_pixel, y2_pixel = self.latest_objects[target]
            w_real = self.config['LEBAR_RIIL'][target]
            
            # 1. Kalibrasi Geometri Lebar (Focal Length)
            new_focal = (jarak_fisik * w_pixel) / w_real
            self.config['FOCAL_LENGTH_WIDTH'] = new_focal
            
            # 2. Kalibrasi Titik Tumpu Lantai Dinamis (Otomatis mengambil koordinat y2 saat ini)
            # Kita set batas bahaya optik sedikit di atas koordinat saat kamu berdiri uji coba
            self.config['PIXEL_Y2_BATAS'] = int(y2_pixel * 0.95)
            
            self.save_config()
            return True, new_focal
        return False, 0

    def generate_frames(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue

            results = self.model(frame, stream=True, verbose=False)
            current_objects = {}

            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    class_name = self.model.names[int(box.cls[0])]
                    
                    if class_name in self.config['LEBAR_RIIL']:
                        pixel_width = x2 - x1
                        if pixel_width == 0: continue
                        
                        # Simpan data lebar dan posisi bawah objek
                        current_objects[class_name] = (pixel_width, y2)
                        
                        # Ambil parameter dinamis dari JSON
                        f_width = self.config['FOCAL_LENGTH_WIDTH']
                        jarak_bahaya = self.config['JARAK_BAHAYA']
                        y2_batas = self.config['PIXEL_Y2_BATAS']
                        w_real = self.config['LEBAR_RIIL'][class_name]
                        
                        # Kalkulasi Jarak Utama
                        jarak_meter = (w_real * f_width) / pixel_width
                        
                        # PROTEKSI GROUND DINAMIS (Menggunakan hasil kalibrasi JSON)
                        if y2 > y2_batas:
                            jarak_meter = min(jarak_meter, 0.15)

                        # Set Visual Alarm
                        warna = (0, 0, 255) if jarak_meter <= jarak_bahaya else (0, 255, 0)
                        status = f"CRITICAL! {jarak_meter:.2f} M" if jarak_meter <= jarak_bahaya else f"CLEAR | {jarak_meter:.2f} M"

                        cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
                        cv2.putText(frame, f"{class_name.upper()}", (x1, y1 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, warna, 2)
                        cv2.putText(frame, status, (x1, y1 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.4, warna, 2)

            self.latest_objects = current_objects
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')