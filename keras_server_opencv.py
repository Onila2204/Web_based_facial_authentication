# Facial Authentication Server - OpenCV LBPH Version
# COMPATIBLE WITH: Python 3.14, NumPy 2.x, OpenCV 4.13+
# Replaces broken Keras model with OpenCV LBPH face recognizer

import os
import numpy as np
import cv2
import time
import collections
from collections import defaultdict
from sqlalchemy.orm import sessionmaker
from tabledef import *
engine = create_engine('sqlite:///login_db.db', echo=True)

import pickle
import os.path
from PIL import Image
import flask
from flask import request, url_for, Response
from flask import flash, redirect, render_template, request, session, abort
import requests
import io

# ============== RATE LIMITING ==============
class SimpleRateLimiter:
    def __init__(self, max_requests=5, window_seconds=60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests = collections.defaultdict(list)
    
    def is_allowed(self, identifier):
        now = time.time()
        self.requests[identifier] = [t for t in self.requests[identifier] if now - t < self.window_seconds]
        if len(self.requests[identifier]) >= self.max_requests:
            return False
        self.requests[identifier].append(now)
        return True
    
    def get_remaining(self, identifier):
        now = time.time()
        self.requests[identifier] = [t for t in self.requests[identifier] if now - t < self.window_seconds]
        return max(0, self.max_requests - len(self.requests[identifier]))

login_limiter = SimpleRateLimiter(max_requests=5, window_seconds=60)
signup_limiter = SimpleRateLimiter(max_requests=3, window_seconds=300)
predict_limiter = SimpleRateLimiter(max_requests=10, window_seconds=60)

# ============== LIVENESS DETECTION ==============
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("WARNING: dlib not installed. Liveness detection will use fallback methods.")

LEFT_EYE_INDICES = [36, 37, 38, 39, 40, 41]
RIGHT_EYE_INDICES = [42, 43, 44, 45, 46, 47]
MOUTH_INDICES = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67]

def calculate_ear(eye_landmarks):
    if len(eye_landmarks) < 6:
        return 1.0
    A = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
    B = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
    C = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
    if C == 0:
        return 1.0
    ear = (A + B) / (2.0 * C)
    return ear

def calculate_mar(mouth_landmarks):
    if len(mouth_landmarks) < 12:
        return 0.0
    A = np.linalg.norm(np.array(mouth_landmarks[2]) - np.array(mouth_landmarks[10]))
    B = np.linalg.norm(np.array(mouth_landmarks[4]) - np.array(mouth_landmarks[8]))
    C = np.linalg.norm(np.array(mouth_landmarks[0]) - np.array(mouth_landmarks[6]))
    if C == 0:
        return 0.0
    mar = (A + B) / (2.0 * C)
    return mar

class LivenessDetector:
    def __init__(self):
        self.ear_threshold = 0.25
        self.mar_threshold = 0.6
        self.blink_required = True
        self.mouth_open_required = False
        self.consecutive_frames = 2
        self.frame_buffer = []
        self.blink_detected = False
        self.mouth_open_detected = False
        self.eye_closed_frames = 0
        self.liveness_confirmed = False
        self.detector = None
        self.predictor = None
        
        if DLIB_AVAILABLE:
            try:
                self.detector = dlib.get_frontal_face_detector()
                predictor_path = "shape_predictor_68_face_landmarks.dat"
                if os.path.exists(predictor_path):
                    self.predictor = dlib.shape_predictor(predictor_path)
                    print("Liveness detector initialized with dlib landmarks")
                else:
                    print(f"WARNING: {predictor_path} not found.")
            except Exception as e:
                print(f"Error initializing dlib: {e}")
    
    def detect_liveness(self, image_path):
        if not DLIB_AVAILABLE or self.predictor is None:
            return self._fallback_liveness(image_path)
        
        img = cv2.imread(image_path)
        if img is None:
            return False, "Could not read image", {}
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray, 0)
        
        if len(faces) == 0:
            return False, "No face detected", {}
        
        details = {
            'blink_detected': False,
            'mouth_open_detected': False,
            'ear': 1.0,
            'mar': 0.0,
            'faces_found': len(faces)
        }
        
        for face in faces:
            landmarks = self.predictor(gray, face)
            left_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in LEFT_EYE_INDICES]
            right_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in RIGHT_EYE_INDICES]
            mouth = [(landmarks.part(i).x, landmarks.part(i).y) for i in MOUTH_INDICES]
            
            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0
            mar = calculate_mar(mouth)
            
            details['ear'] = avg_ear
            details['mar'] = mar
            
            if avg_ear < self.ear_threshold:
                self.eye_closed_frames += 1
                if self.eye_closed_frames >= self.consecutive_frames:
                    self.blink_detected = True
                    details['blink_detected'] = True
            else:
                if self.eye_closed_frames > 0:
                    if self.eye_closed_frames >= self.consecutive_frames:
                        self.blink_detected = True
                self.eye_closed_frames = 0
            
            if mar > self.mar_threshold:
                self.mouth_open_detected = True
                details['mouth_open_detected'] = True
        
        is_live = True
        reason = "Face detected"
        
        if self.blink_required and not self.blink_detected:
            is_live = False
            reason = "No blink detected. Please blink your eyes."
        
        if self.mouth_open_required and not self.mouth_open_detected:
            is_live = False
            reason = "Please open your mouth slightly."
        
        face_region = self._extract_face_region(img, faces[0])
        if face_region is not None:
            laplacian_var = cv2.Laplacian(face_region, cv2.CV_64F).var()
            details['texture_variance'] = laplacian_var
            if laplacian_var < 50:
                is_live = False
                reason = "Possible photo/spoof detected (low texture variance)."
        
        return is_live, reason, details
    
    def _fallback_liveness(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            return False, "Could not read image", {}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        face_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        details = {'texture_variance': laplacian_var, 'faces_found': len(faces), 'method': 'fallback'}
        if len(faces) == 0:
            return False, "No face detected", details
        if laplacian_var < 100:
            return False, "Possible photo/spoof detected (low texture variance).", details
        return True, "Basic liveness check passed", details
    
    def _extract_face_region(self, img, face_rect):
        x, y, w, h = face_rect.left(), face_rect.top(), face_rect.width(), face_rect.height()
        x = max(0, x)
        y = max(0, y)
        return img[y:y+h, x:x+w]
    
    def reset(self):
        self.blink_detected = False
        self.mouth_open_detected = False
        self.eye_closed_frames = 0
        self.liveness_confirmed = False
        self.frame_buffer = []

liveness_detector = LivenessDetector()

# ============== OPENCV FACE RECOGNITION ==============
class OpenCVFaceRecognizer:
    def __init__(self):
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.face_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')
        self.user_labels = {}
        self.label_users = {}
        self.trained = False
        self.model_path = 'database/lbph_model.xml'
        self.labels_path = 'database/lbph_labels.pickle'
        self.load_model()
    
    def load_model(self):
        if os.path.exists(self.model_path) and os.path.exists(self.labels_path):
            self.recognizer.read(self.model_path)
            with open(self.labels_path, 'rb') as f:
                data = pickle.load(f)
                self.user_labels = data['user_labels']
                self.label_users = data['label_users']
                self.trained = True
            print(f"LBPH model loaded with {len(self.user_labels)} users")
        else:
            print("No existing LBPH model found. Will train on first registration.")
    
    def save_model(self):
        self.recognizer.write(self.model_path)
        with open(self.labels_path, 'wb') as f:
            pickle.dump({
                'user_labels': self.user_labels,
                'label_users': self.label_users
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    def extract_face(self, image_path, target_size=(200, 200)):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        faces = self.face_cascade.detectMultiScale(img, 1.3, 5)
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        face = img[y:y+h, x:x+w]
        face = cv2.resize(face, target_size)
        return face
    
    def add_user(self, email, image_path):
        face = self.extract_face(image_path)
        if face is None:
            return False, "No face detected in image"
        
        if email not in self.user_labels:
            label_id = len(self.user_labels)
            self.user_labels[email] = label_id
            self.label_users[label_id] = email
        else:
            label_id = self.user_labels[email]
        
        faces = []
        labels = []
        
        for user_email, user_label in self.user_labels.items():
            user_img_path = f'saved_image/user_{user_email}.jpg'
            if os.path.exists(user_img_path):
                user_face = cv2.imread(user_img_path, cv2.IMREAD_GRAYSCALE)
                if user_face is not None:
                    faces.append(user_face)
                    labels.append(user_label)
        
        faces.append(face)
        labels.append(label_id)
        cv2.imwrite(f'saved_image/user_{email}.jpg', face)
        
        if len(faces) >= 1:
            self.recognizer.train(faces, np.array(labels))
            self.trained = True
            self.save_model()
            return True, "User added and model trained"
        
        return False, "Training failed"
    
    def predict(self, image_path, confidence_threshold=100):
        if not self.trained:
            return None, 999, False, "Model not trained"
        
        face = self.extract_face(image_path)
        if face is None:
            return None, 999, False, "No face detected"
        
        label_id, confidence = self.recognizer.predict(face)
        email = self.label_users.get(label_id, 'Unknown')
        
        if confidence < confidence_threshold and email != 'Unknown':
            return email, confidence, True, f"Recognized {email} with confidence {confidence:.1f}"
        else:
            return 'Unknown Person', confidence, False, f"Unknown (confidence: {confidence:.1f})"

face_recognizer = OpenCVFaceRecognizer()

# ============== FLASK APP ==============
app = flask.Flask(__name__)
app.secret_key = os.urandom(24)

user_db = None
face_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')

def face_present(image_path):
    img = cv2.imread(image_path, -1)
    save_loc = 'saved_image/new.jpg'
    face_present_flag = False
    
    if img is None:
        return False
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        roi_color = img[y-90:y+h+70, x-50:x+w+50]
        if roi_color.size > 0:
            roi_color = cv2.resize(roi_color, (200, 200))
            cv2.imwrite(save_loc, roi_color)
            face_present_flag = True
        cv2.rectangle(img, (x-10, y-70), (x+w+20, y+h+40), (15, 175, 61), 4)
        cv2.imwrite('static/saved_images/bounded.jpg', img)
    
    return face_present_flag

@app.route('/dashboard')
def dashboard():
    return flask.render_template('dashboard.html')

@app.route('/')
def index():
    if not session.get('logged_in'):
        return flask.render_template("index.html")
    else:
        return dashboard()

@app.route('/login')
def login():
    return flask.render_template("login.html")

@app.route('/authenticate_user', methods=["POST"])
def authenticate_user():
    client_ip = request.remote_addr
    if not login_limiter.is_allowed(client_ip):
        flash('Too many login attempts. Please try again later.')
        return login()
    
    POST_USERNAME = str(request.form['exampleInputEmail1'])
    POST_PASSWORD = str(request.form['exampleInputPassword1'])
    
    Session = sessionmaker(bind=engine)
    s = Session()
    query = s.query(User).filter(User.username.in_([POST_USERNAME]), User.password.in_([POST_PASSWORD]))
    result = query.first()
    
    if result:
        session['logged_in'] = True
        session['user_email'] = POST_USERNAME
        return dashboard()
    else:
        flash('wrong password!')
    return login()

@app.route("/logout", methods=['POST'])
def logout():
    session['logged_in'] = False
    session.pop('user_email', None)
    liveness_detector.reset()
    return index()

@app.route('/sign_up')
def sign_up():
    return flask.render_template("sign_up.html")

@app.route('/signup_user', methods=["POST"])
def signup_user():
    client_ip = request.remote_addr
    if not signup_limiter.is_allowed(client_ip):
        return flask.jsonify({
            'registration': False, 'face_present': False, 'duplicate': False,
            'error': 'Too many signup attempts. Please try again in 5 minutes.'
        })
    
    user_status = {'registration': False, 'face_present': False, 'duplicate': False}
    
    if flask.request.method == "POST":
        POST_USERNAME = str(request.form['email'])
        POST_PASSWORD = str(request.form['pass'])
        NAME = str(request.form['name'])
        
        Session = sessionmaker(bind=engine)
        s = Session()
        existing = s.query(User).filter(User.username == POST_USERNAME).first()
        
        if existing:
            user_status['duplicate'] = True
            return flask.jsonify(user_status)
        
        if flask.request.files.get("image"):
            image = flask.request.files["image"].read()
            image = np.array(Image.open(io.BytesIO(image)))
            cv2.imwrite('saved_image/new.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
            is_live, reason, details = liveness_detector.detect_liveness('saved_image/new.jpg')
            if not is_live:
                user_status['face_present'] = False
                user_status['error'] = reason
                user_status['liveness_details'] = details
                return flask.jsonify(user_status)
            
            valid_face = face_present('saved_image/new.jpg')
            user_status['face_present'] = valid_face
            user_status['liveness'] = details
            
            if valid_face:
                success, msg = face_recognizer.add_user(POST_USERNAME, 'saved_image/new.jpg')
                if success:
                    user = User(POST_USERNAME, POST_PASSWORD)
                    s.add(user)
                    s.commit()
                    
                    user_status['registration'] = True
                    session['logged_in'] = True
                    session['user_email'] = POST_USERNAME
                    session['user_name'] = NAME
                    print(f'User {POST_USERNAME} added successfully')
                else:
                    user_status['face_present'] = False
                    user_status['error'] = msg
        else:
            user_status['face_present'] = False
    
    return flask.jsonify(user_status)

@app.route("/predict", methods=["POST"])
def predict():
    client_ip = request.remote_addr
    if not predict_limiter.is_allowed(client_ip):
        return flask.jsonify({
            "success": False,
            "error": "Too many authentication attempts. Please try again later.",
            "rate_limit_remaining": 0
        })
    
    data = {"success": False}
    data['authenticate'] = False
    data['rate_limit_remaining'] = predict_limiter.get_remaining(client_ip)
    
    if flask.request.method == "POST":
        if flask.request.files.get("image"):
            image = flask.request.files["image"].read()
            image = np.array(Image.open(io.BytesIO(image)))
            cv2.imwrite('saved_image/new.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
            is_live, reason, liveness_details = liveness_detector.detect_liveness('saved_image/new.jpg')
            
            if not is_live:
                data["success"] = True
                data["min_dist"] = 'NaN'
                data['email'] = 'NaN'
                data['name'] = 'NaN'
                data['face_present'] = True
                data['authenticate'] = False
                data['liveness_failed'] = True
                data['liveness_reason'] = reason
                data['liveness_details'] = liveness_details
                data['hint'] = "Please ensure you are a real person. Blink your eyes or open your mouth."
                return flask.jsonify(data)
            
            valid_face = face_present('saved_image/new.jpg')
            
            if valid_face:
                identity, confidence, authenticate, msg = face_recognizer.predict('saved_image/new.jpg')
                
                data["min_dist"] = str(confidence)
                data['email'] = identity
                
                if identity != 'Unknown Person':
                    data['name'] = session.get('user_name', identity.split('@')[0])
                else:
                    data['name'] = 'Unknown Person'
                
                data['face_present'] = True
                data['authenticate'] = authenticate
                data['liveness_passed'] = True
                data['liveness_details'] = liveness_details
            else:
                data["min_dist"] = 'NaN'
                data['identity'] = 'NaN'
                data['name'] = 'NaN'
                data['face_present'] = False
                data['authenticate'] = False
                print('No subject detected !')
            
            data["success"] = True
        
        if data['authenticate']:
            session['logged_in'] = True
            session['user_email'] = data.get('email', '')
        else:
            flash('Unknown Person!')
    
    data['rate_limit_remaining'] = predict_limiter.get_remaining(client_ip)
    return flask.jsonify(data)

@app.route('/liveness_status')
def liveness_status():
    return flask.jsonify({
        'blink_required': liveness_detector.blink_required,
        'mouth_open_required': liveness_detector.mouth_open_required,
        'blink_detected': liveness_detector.blink_detected,
        'mouth_open_detected': liveness_detector.mouth_open_detected,
        'dlib_available': DLIB_AVAILABLE,
        'predictor_loaded': liveness_detector.predictor is not None
    })

@app.route('/reset_liveness', methods=['POST'])
def reset_liveness():
    liveness_detector.reset()
    return flask.jsonify({'status': 'reset'})

if __name__ == "__main__":
    print("=" * 60)
    print("FACIAL AUTHENTICATION SERVER - OpenCV LBPH Version")
    print("Python 3.14 / OpenCV 4.13 Compatible")
    print("=" * 60)
    print("Features: Liveness Detection | Rate Limiting | Anti-Spoofing")
    print("Model: OpenCV LBPH Face Recognizer")
    print("=" * 60)
    
    os.makedirs('saved_image', exist_ok=True)
    os.makedirs('static/saved_images', exist_ok=True)
    os.makedirs('database', exist_ok=True)
    
    if not DLIB_AVAILABLE or liveness_detector.predictor is None:
        print("\nIMPORTANT: For full liveness detection, install dlib and download:")
        print("  pip install dlib")
        print("  wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print("  bunzip2 shape_predictor_68_face_landmarks.dat.bz2")
        print()
    
    print("Starting server on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)