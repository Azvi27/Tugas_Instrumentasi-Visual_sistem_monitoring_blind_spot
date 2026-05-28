
# 🚚 Sistem Instrumentasi Monitoring & Kalibrasi Blind Spot Truk Berbasis AI (YOLOv8 & Flask)

Sistem ini merupakan sebuah purwarupa instrumentasi keselamatan berkendara yang dirancang untuk mendeteksi Objek Rentan Jalan (*Vulnerable Road Users* seperti pejalan kaki, pesepeda, dan pengendara sepeda motor) di area *blind spot* truk secara *real-time*. 

Sistem ini mengintegrasikan deteksi objek 2D berbasis **YOLOv8** dengan algoritma **Estimasi Jarak Geometri Vertikal/Horizontal** serta memiliki fitur **Kalibrasi Dinamis** langsung melalui antarmuka web (GUI Browser) tanpa perlu mengubah kode program secara manual.

---

## ✨ Fitur Utama
* **Real-time Object Detection:** Memanfaatkan model YOLOv8 (v8n) untuk mendeteksi `person`, `motorcycle`, `car`, dan `bicycle`.
* **Dynamic Distance Estimation:** Menghitung jarak objek dalam satuan meter secara *real-time* menggunakan prinsip geometri kamera (*Triangle Similarity*).
* **Ground-Proximity Protection:** Fitur pengaman koordinat batas bawah ($y_2$) untuk mendeteksi objek yang terhalang sebagian (*occlusion*) atau berada terlalu dekat dengan bodi truk.
* **Interactive GUI Dashboard:** Tampilan *Dark Mode* modern berbasis Flask untuk monitoring supir truk.
* **On-the-Fly Calibration:** Menu kalibrasi instan langsung dari browser untuk memperbarui nilai *Focal Length* kamera dan menyimpannya otomatis ke file konfigurasi eksternal (`konfigurasi.json`).

---

## 📂 Struktur Arsitektur Proyek (Modular)

Proyek ini dirancang menggunakan pendekatan arsitektur terpisah (modular) untuk memisahkan logika kecerdasan buatan dengan antarmuka pengguna:

```text
proyek_blindspot_truk/
│
├── main.py                # Controller Utama & Web Server (Flask)
├── logika_ai.py           # Engine AI, OpenCV Capture, & Logika Geometri Matematika
├── konfigurasi.json       # Basis Data JSON tempat menyimpan parameter hasil kalibrasi
│
└── templates/
    └── index.html         # View / Antarmuka Grafis (GUI Browser Modern)

```

---

## 🛠️ Prasyarat & Instalasi

### 1. Kloning Repositori

```bash
git clone [https://github.com/Azvi27/Tugas_Instrumentasi-Visual_sistem_monitoring_blind_spot.git](https://github.com/Azvi27/Tugas_Instrumentasi-Visual_sistem_monitoring_blind_spot.git)
cd proyek_blindspot_truk

```

### 2. Setup Virtual Environment (Linux/WSL)

```bash
python3 -m venv venv
source venv/bin/activate

```

### 3. Instalasi Library yang Dibutuhkan

```bash
pip install opencv-python ultralytics flask

```

---

## 🚀 Cara Menjalankan Sistem

1. Pastikan kamera USB (Webcam) sudah terhubung dan terbaca di sistem (Jika menggunakan WSL2, pastikan jembatan `usbipd` sudah ter-*attach* dengan benar).
2. Jalankan server utama melalui terminal:
```bash
python main.py

```


3. Buka browser di sistem operasi Anda, lalu akses alamat:
```text
http://localhost:5000

```



---

## 🎯 Prosedur Kalibrasi Pertama Kali

Untuk memastikan pembacaan jarak (meter) sesuai dengan spesifikasi lensa kamera Anda, lakukan langkah kalibrasi berikut:

1. Tempatkan objek uji (misal: Manusia/`PERSON`) pada jarak fisik yang terukur pasti (misal: **2.0 Meter** dari lensa kamera).
2. Lihat pada halaman browser, pastikan kotak deteksi AI menangkap objek tersebut dengan stabil.
3. Pada panel **Kalibrasi Geometri Dinamis** di sisi kanan:
* Pilih objek acuan: `PERSON`
* Masukkan jarak pengukuran manual: `2.0`


4. Klik tombol **Jalankan Kalibrasi**.
5. Sistem akan otomatis menghitung ulang nilai *Focal Length* horizontal kamera Anda dan menguncinya ke dalam file `konfigurasi.json`. Jarak objek pada layar monitor kini akan langsung terbaca akurat.

---

## 🔬 Methodology & Rumus Geometri

Sistem ini mengubah representasi dimensi piksel 2D pada layar menjadi satuan jarak linear (Meter) menggunakan asas kesebangunan segitiga (*Triangle Similarity*):

$$D = \frac{W_{real} \times f_{width}}{w_{pixel}}$$

Dimana:

* $D$ = Estimasi Jarak Objek (Meter)
* $W_{real}$ = Dimensi Lebar Asli Objek di Dunia Nyata (Contoh: Lebar Bahu Manusia $\approx 0.5\text{ m}$)
* $f_{width}$ = *Focal Length* Kamera hasil kalibrasi (Piksel)
* $w_{pixel}$ = Lebar Kotak Deteksi (*Bounding Box Width*) pada citra digital (Piksel)

