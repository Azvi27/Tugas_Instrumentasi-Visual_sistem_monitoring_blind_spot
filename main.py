from flask import Flask, render_template, Response, request, jsonify
from logika_ai import BlindSpotSystem

app = Flask(__name__)

# Instansiasi objek logika AI kita
sistem_ai = BlindSpotSystem()

@app.route('/')
def index():
    # Menampilkan halaman GUI utama
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    # Mengalirkan data gambar realtime dari kamera USB ke tag <img> di HTML
    return Response(sistem_ai.generate_frames(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/kalibrasi', methods=['POST'])
def api_kalibrasi():
    data = request.get_json()
    target = data.get('target_object')
    distance = float(data.get('actual_distance'))
    
    # Panggil fungsi kalibrasi di logika_ai tanpa mengganggu aliran video
    sukses, focal_baru = sistem_ai.hitung_kalibrasi_baru(target, distance)
    
    if sukses:
        return jsonify({'status': 'success', 'focal_length': focal_baru})
    else:
        return jsonify({'status': 'error', 'message': f'Objek {target} harus berdiri di depan kamera saat tombol diklik!'})

@app.route('/api/pengaturan', methods=['POST'])
def api_pengaturan():
    data = request.get_json()
    sistem_ai.config['JARAK_BAHAYA'] = float(data.get('danger_zone'))
    sistem_ai.save_config()
    return jsonify({'status': 'success'})

if __name__ == '__main__':
    # Berjalan di port 5000
    app.run(host='0.0.0.0', port=5000, threaded=True)