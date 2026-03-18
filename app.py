from flask import Flask, render_template, Response, jsonify, request
import base64
import cv2
import numpy as np
from utils import detect_and_anonymize, extract_face
from model import FaceRecognitionModel
from privacy import pseudonymize_embedding, lookup_pseudonym
from privacy_filter import apply_privacy_filter

app = Flask(__name__)

# instantiate a model placeholder (untrained for this demo)
model = FaceRecognitionModel(input_shape=(96,96,3), num_classes=5)

# video capture for camera
cap = cv2.VideoCapture(0)
# store most recent frame for recognition endpoint
last_frame = None
# log the first frame capture once for debugging
first_frame_logged = False


def gen_frames():
    global last_frame
    global first_frame_logged
    while True:
        success, frame = cap.read()
        if not success:
            break
        # save raw frame for later recognition requests
        last_frame = frame.copy()
        if not first_frame_logged:
            print('[server] first video frame captured')
            first_frame_logged = True
        # detect faces and anonymize in frame
        processed, faces = detect_and_anonymize(frame)
        # convert BGR to RGB for display in browser
        ret, buffer = cv2.imencode('.jpg', processed)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/recognize', methods=['POST'])
def recognize():
    # use the latest frame captured by the generator rather than
    # trying to open the camera again (which often fails during streaming)
    global last_frame
    if last_frame is None:
        return jsonify({'error': 'no frame available yet'}), 500

    frame = last_frame.copy()
    processed, faces = detect_and_anonymize(frame)
    if len(faces) == 0:
        return jsonify({'status': 'no face detected'})

    # take the first detected face
    face_array = extract_face(frame, faces[0])
    face_array = np.expand_dims(face_array, axis=0)

    # compute embedding (dummy model untrained but shows workflow)
    embedding = model.get_embedding(face_array)
    embedding = embedding.flatten()

    pseudo = pseudonymize_embedding(embedding)
    return jsonify({'pseudonym': pseudo})


@app.route('/status')
def status():
    """Return whether the video stream has produced a frame and how many faces are present."""
    global last_frame
    available = last_frame is not None
    faces_count = 0
    if available:
        # run a quick detection on a copy to avoid modifying stored frame
        _, faces = detect_and_anonymize(last_frame.copy())
        faces_count = len(faces)
    return jsonify({'frame_available': available, 'faces': faces_count})


@app.route('/recognize_image', methods=['POST'])
def recognize_image():
    """Accept a base64-encoded image from the browser, run detection and pseudonymize."""
    payload = request.get_json(silent=True)
    if not payload or 'image' not in payload:
        return jsonify({'error': 'no image provided'}), 400

    img_b64 = payload['image']
    # strip data URI prefix if present
    if img_b64.startswith('data:'):
        img_b64 = img_b64.split(',', 1)[1]

    try:
        img_bytes = base64.b64decode(img_b64)
    except Exception:
        return jsonify({'error': 'invalid base64 image'}), 400

    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'error': 'could not decode image'}), 400

    processed, faces = detect_and_anonymize(img)
    
    # apply privacy filtering: strip metadata and optionally blur background
    blur_bg = payload.get('blur_background', False)
    img = apply_privacy_filter(img, faces, blur_bg=blur_bg)
    # re-detect after privacy filtering
    processed, faces = detect_and_anonymize(img)
    
    if len(faces) == 0:
        return jsonify({'status': 'no face detected'})

    face_array = extract_face(img, faces[0])
    face_array = np.expand_dims(face_array, axis=0)
    embedding = model.get_embedding(face_array).flatten()
    pseudo = pseudonymize_embedding(embedding)
    return jsonify({'pseudonym': pseudo, 'privacy_applied': blur_bg})


if __name__ == '__main__':
    app.run(debug=True)
