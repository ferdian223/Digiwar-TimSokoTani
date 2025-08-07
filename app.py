from flask import Flask, render_template, Response, jsonify
from flask_socketio import SocketIO, emit
import cv2
import numpy as np
import os
import time
import base64
import threading
from datetime import datetime

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Inisialisasi variabel global
passenger_count = 0
is_detection_active = True
video_paused = False
cap = None
model = None

# Parameter untuk deteksi jarak jauh
DETECTION_CONFIDENCE = 0.25  # Menurunkan threshold untuk mendeteksi objek yang lebih jauh
NMS_THRESHOLD = 0.4
MIN_OBJECT_HEIGHT = 10 # Menurunkan tinggi minimum objek untuk deteksi jarak jauh
MAX_OBJECT_HEIGHT = 2000  # Meningkatkan tinggi maksimum
ASPECT_RATIO_RANGE = (0.5, 10.0)  # Melebarkan rasio aspek untuk manusia

# Parameter kamera (dalam piksel)
FRAME_HEIGHT = 1080  # Tinggi frame kamera
REFERENCE_HEIGHT_AT_1M = 100  # Menyesuaikan tinggi referensi

# Muat kelas COCO
with open('coco.names', 'r') as f:
    classes = [line.strip() for line in f.readlines()]
    print(f"Kelas yang tersedia: {classes}")

# Muat model YOLOv4-tiny
def load_model():
    print("Memuat model YOLOv4-tiny...")
    try:
        net = cv2.dnn.readNet('yolov4-tiny.weights', 'yolov4-tiny.cfg')
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        print("Model YOLOv4-tiny berhasil dimuat")
        return net
    except Exception as e:
        print(f"Gagal memuat model: {e}")
        return None

# Inisialisasi model
model = load_model()

def calculate_distance(pixel_height):
    """
    Menghitung jarak ke objek berdasarkan tinggi piksel
    Semakin kecil objek terlihat, semakin jauh jaraknya
    """
    if pixel_height == 0:
        return 0
    # Rumus sederhana: jarak = (tinggi_referensi * jarak_referensi) / tinggi_piksel
    distance = (REFERENCE_HEIGHT_AT_1M * 1.0) / (pixel_height / FRAME_HEIGHT)
    return min(max(distance, 0), 20)  # Batasi jarak maksimum 20 meter

def detect_objects(frame, net):
    if net is None:
        print("Model tidak tersedia")
        return 0, frame, 0
        
    height, width = frame.shape[:2]
    display_frame = frame.copy()
    
    # Resize for better performance
    target_size = 416
    blob = cv2.dnn.blobFromImage(
        frame, 
        1/255.0, 
        (target_size, target_size), 
        swapRB=True, 
        crop=False
    )
    net.setInput(blob)
    
    # Get output layers
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    
    # Run detection
    outputs = net.forward(output_layers)
    
    # Process detections
    class_ids = []
    confidences = []
    boxes = []
    
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            # Only process person detections with sufficient confidence
            if confidence > DETECTION_CONFIDENCE and class_id == 0:
                box = detection[0:4] * np.array([width, height, width, height])
                (center_x, center_y, w, h) = box.astype('int')
                
                # Calculate box coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                # Ensure coordinates are within frame
                x, y = max(0, x), max(0, y)
                w, h = min(width - x, w), min(height - y, h)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    
    # Apply non-maximum suppression
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, DETECTION_CONFIDENCE, NMS_THRESHOLD)
    
    # Draw detections
    people_count = 0
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            
            # Draw bounding box
            color = (0, 255, 0)  # Green
            cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw label with confidence
            label = f"Person {confidences[i]:.1%}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(display_frame, (x, y - 25), (x + label_w, y), color, -1)
            cv2.putText(display_frame, label, (x, y - 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            
            people_count += 1
    
    return people_count, display_frame, 0

def init_camera():
    global cap
    if cap is not None:
        cap.release()
    
    # Gunakan kamera dengan resolusi maksimum
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # Gunakan DirectShow untuk Windows
    
    # Atur resolusi maksimum yang didukung
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 15)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Matikan autofocus untuk jarak jauh
    cap.set(cv2.CAP_PROP_FOCUS, 0)      # Set focus ke infinity
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimalkan latency
    
    return cap

def generate_frames():
    global passenger_count, cap, model
    
    print("Menginisialisasi kamera...")
    cap = init_camera()
    
    if not cap.isOpened():
        error_msg = "Gagal mengakses kamera. Pastikan kamera terhubung dan tidak digunakan aplikasi lain."
        print(error_msg)
        socketio.emit('detection_status', {
            'message': error_msg, 
            'is_ok': False
        })
        return
    
    print("Memulai loop deteksi...")
    
    # Variabel untuk smoothing
    prev_counts = []
    SMOOTHING_WINDOW = 3
    
    while cap.isOpened():
        if not is_detection_active:
            time.sleep(1)
            continue
            
        if video_paused:
            time.sleep(0.1)
            continue
        
        # Kosongkan buffer kamera
        for _ in range(2):
            cap.grab()
        
        ret, frame = cap.read()
        if not ret:
            print("Gagal mengambil frame dari kamera")
            break
        
        try:
            # Deteksi objek
            count, processed_frame, avg_distance = detect_objects(frame, model)
            
            # Smoothing jumlah orang
            prev_counts.append(count)
            if len(prev_counts) > SMOOTHING_WINDOW:
                prev_counts.pop(0)
            
            # Gunakan modus untuk hasil yang lebih stabil
            if len(prev_counts) > 0:
                passenger_count = max(set(prev_counts), key=prev_counts.count)
            
            # Tampilkan informasi
            cv2.putText(processed_frame, f'Jumlah Orang: {passenger_count}', (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(processed_frame, f'Jarak Rata-rata: {avg_distance:.1f} meter', (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Kirim update melalui WebSocket
            socketio.emit('update_passenger_count', {
                'count': passenger_count, 
                'timestamp': datetime.now().strftime("%H:%M:%S")
            })
            
            # Konversi frame ke format base64
            _, buffer = cv2.imencode('.jpg', processed_frame)
            frame_data = base64.b64encode(buffer).decode('utf-8')
            socketio.emit('video_frame', frame_data)
            
            # Tombol untuk keluar (tekan 'q')
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
            socketio.emit('detection_status', {
                'message': f'Error: {str(e)}', 
                'is_ok': False
            })
            time.sleep(1)
    
    print("Membersihkan sumber daya...")
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), 
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('detection_status', {
        'message': 'Mengaktifkan kamera...', 
        'is_ok': True
    })

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

@socketio.on('toggle_pause')
def handle_toggle_pause(data):
    global video_paused
    video_paused = data.get('paused', False)
    status = 'dijeda' if video_paused else 'dilanjutkan'
    emit('detection_status', {
        'message': f'Kamera {status}', 
        'is_ok': True
    })

def run_detection():
    if model is None:
        print("Gagal memuat model deteksi")
        socketio.emit('detection_status', {
            'message': 'Gagal memuat model deteksi', 
            'is_ok': False
        })
        return
    generate_frames()

if __name__ == '__main__':
    # Mulai thread untuk deteksi penumpang
    detection_thread = threading.Thread(target=run_detection)
    detection_thread.daemon = True
    detection_thread.start()
    
    # Jalankan aplikasi
    try:
        socketio.run(app, host='127.0.0.1', port=5001, debug=True, use_reloader=False)
    except KeyboardInterrupt:
        print("\nMenghentikan server...")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
        print("Aplikasi dihentikan.")