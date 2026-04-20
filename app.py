import pickle
import threading
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from flask import Flask, render_template, Response, jsonify

app = Flask(__name__)

# ── Load trained model ──────────────────────────────────────────
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# ── Configure MediaPipe Hand Landmarker ─────────────────────────
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    running_mode=vision.RunningMode.IMAGE,
)
detector = vision.HandLandmarker.create_from_options(options)

# ── Shared prediction state ─────────────────────────────────────
current_prediction = {"letter": "", "confidence": 0.0}
prediction_lock = threading.Lock()

# ── Hand landmark drawing config ────────────────────────────────
FINGER_CONNECTIONS = {
    'thumb':  [(0, 1), (1, 2), (2, 3), (3, 4)],
    'index':  [(5, 6), (6, 7), (7, 8)],
    'middle': [(9, 10), (10, 11), (11, 12)],
    'ring':   [(13, 14), (14, 15), (15, 16)],
    'pinky':  [(17, 18), (18, 19), (19, 20)],
    'palm':   [(0, 5), (5, 9), (9, 13), (13, 17), (0, 17)],
}

# BGR colours
FINGER_COLORS = {
    'thumb':  (107, 107, 255),
    'index':  (196, 205, 78),
    'middle': (209, 183, 69),
    'ring':   (180, 206, 150),
    'pinky':  (87, 202, 254),
    'palm':   (221, 160, 221),
}


def draw_hand_landmarks(image, landmarks):
    h, w, _ = image.shape
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for finger, conns in FINGER_CONNECTIONS.items():
        color = FINGER_COLORS[finger]
        for s, e in conns:
            cv2.line(image, pts[s], pts[e], color, 3, cv2.LINE_AA)

    for i, pt in enumerate(pts):
        cv2.circle(image, pt, 6, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(image, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
        if i in (4, 8, 12, 16, 20):          # finger-tips
            cv2.circle(image, pt, 7, (0, 200, 255), 2, cv2.LINE_AA)


def generate_frames():
    global current_prediction
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)  # mirror
        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        results = detector.detect(mp_image)

        predicted_letter = ""
        confidence = 0.0

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]
            draw_hand_landmarks(frame, hand_landmarks)

            x_ = [lm.x for lm in hand_landmarks]
            y_ = [lm.y for lm in hand_landmarks]
            z_ = [lm.z for lm in hand_landmarks]

            data_aux = []
            for lm in hand_landmarks:
                data_aux.append(lm.x - min(x_))
                data_aux.append(lm.y - min(y_))
                data_aux.append(lm.z - min(z_))

            max_val = max(data_aux)
            if max_val > 0:
                data_aux = [v / max_val for v in data_aux]

            if len(data_aux) == 63:
                prediction = model.predict([np.asarray(data_aux)])
                proba = model.predict_proba([np.asarray(data_aux)])
                predicted_letter = prediction[0]
                confidence = float(np.max(proba)) * 100

                x1 = int(min(x_) * W) - 15
                y1 = int(min(y_) * H) - 15
                x2 = int(max(x_) * W) + 15
                y2 = int(max(y_) * H) + 15

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2, cv2.LINE_AA)
                label = f"{predicted_letter} ({confidence:.0f}%)"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(frame, (x1, y1 - th - 14), (x1 + tw + 10, y1), (255, 200, 0), -1)
                cv2.putText(frame, label, (x1 + 5, y1 - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

        with prediction_lock:
            current_prediction = {"letter": predicted_letter, "confidence": round(confidence, 1)}

        ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

    cap.release()


# ── Routes ──────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/prediction')
def prediction():
    with prediction_lock:
        return jsonify(current_prediction)


if __name__ == '__main__':
    print("\n\U0001f91f  SignSpeak — ASL Sign Language Detector")
    print("   Open  http://localhost:5000  in your browser\n")
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
