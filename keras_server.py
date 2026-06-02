# Python code for Keras Server with Liveness Detection & Rate Limiting
# Enhanced version with anti-spoofing features

import keras 
from keras import *
from keras.models import load_model
import numpy as np
import tensorflow as tf
import os
import time
import collections
from collections import defaultdict
from sqlalchemy.orm import sessionmaker
from tabledef import *
engine = create_engine('sqlite:///login_db.db', echo=True)

import pickle
import cv2
import os.path
from utility import img_to_encoding, resize_img
from PIL import Image
import flask
from flask import request, url_for, Response
from flask import flash, redirect, render_template, request, session, abort
import requests
import io

# ============== RATE LIMITING ==============
# Simple in-memory rate limiter (for production, use Redis + flask-limiter)
class SimpleRateLimiter:
    def __init__(self, max_requests=5, window_seconds=60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests = collections.defaultdict(list)

    def is_allowed(self, identifier):
        now = time.time()
        # Clean old entries
        self.requests[identifier] = [t for t in self.requests[identifier] if now - t < self.window_seconds]

        if len(self.requests[identifier]) >= self.max_requests:
            return False

        self.requests[identifier].append(now)
        return True

    def get_remaining(self, identifier):
        now = time.time()
        self.requests[identifier] = [t for t in self.requests[identifier] if now - t < self.window_seconds]
        return max(0, self.max_requests - len(self.requests[identifier]))

# Rate limiters for different endpoints
login_limiter = SimpleRateLimiter(max_requests=5, window_seconds=60)      # 5 login attempts per minute
signup_limiter = SimpleRateLimiter(max_requests=3, window_seconds=300)     # 3 signups per 5 minutes
predict_limiter = SimpleRateLimiter(max_requests=10, window_seconds=60)    # 10 face auth attempts per minute

# ============== LIVENESS DETECTION ==============
# Eye Aspect Ratio (EAR) calculation for blink detection
# Using dlib facial landmarks (68 points)

try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("WARNING: dlib not installed. Liveness detection will use fallback methods.")

# Facial landmark indices for eyes (dlib 68-point model)
LEFT_EYE_INDICES = [36, 37, 38, 39, 40, 41]
RIGHT_EYE_INDICES = [42, 43, 44, 45, 46, 47]
MOUTH_INDICES = [48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67]

def calculate_ear(eye_landmarks):
    """Calculate Eye Aspect Ratio for blink detection"""
    if len(eye_landmarks) < 6:
        return 1.0  # Default to open eye if landmarks insufficient

    # Vertical distances
    A = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
    B = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
    # Horizontal distance
    C = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))

    if C == 0:
        return 1.0

    ear = (A + B) / (2.0 * C)
    return ear

def calculate_mar(mouth_landmarks):
    """Calculate Mouth Aspect Ratio for mouth-open detection"""
    if len(mouth_landmarks) < 12:
        return 0.0

    # Vertical distances (upper lip to lower lip)
    A = np.linalg.norm(np.array(mouth_landmarks[2]) - np.array(mouth_landmarks[10]))  # 51 - 59
    B = np.linalg.norm(np.array(mouth_landmarks[4]) - np.array(mouth_landmarks[8]))   # 53 - 57
    # Horizontal distance (mouth corners)
    C = np.linalg.norm(np.array(mouth_landmarks[0]) - np.array(mouth_landmarks[6]))     # 49 - 55

    if C == 0:
        return 0.0

    mar = (A + B) / (2.0 * C)
    return mar

class LivenessDetector:
    """Detects liveness through blink and mouth movement analysis"""

    def __init__(self):
        self.ear_threshold = 0.25  # EAR below this = eye closed
        self.mar_threshold = 0.6  # MAR above this = mouth open
        self.blink_required = True
        self.mouth_open_required = False
        self.consecutive_frames = 2  # Frames required to confirm blink

        # State tracking
        self.frame_buffer = []
        self.blink_detected = False
        self.mouth_open_detected = False
        self.eye_closed_frames = 0
        self.liveness_confirmed = False

        # dlib detector (if available)
        self.detector = None
        self.predictor = None

        if DLIB_AVAILABLE:
            try:
                self.detector = dlib.get_frontal_face_detector()
                # Try to load shape predictor
                predictor_path = "shape_predictor_68_face_landmarks.dat"
                if os.path.exists(predictor_path):
                    self.predictor = dlib.shape_predictor(predictor_path)
                    print("Liveness detector initialized with dlib landmarks")
                else:
                    print(f"WARNING: {predictor_path} not found. Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            except Exception as e:
                print(f"Error initializing dlib: {e}")

    def detect_liveness(self, image_path):
        """
        Analyze image for liveness indicators.
        Returns: (is_live, reason, details_dict)
        """
        if not DLIB_AVAILABLE or self.predictor is None:
            # Fallback: use simple variance/texture analysis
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

            # Extract eye landmarks
            left_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in LEFT_EYE_INDICES]
            right_eye = [(landmarks.part(i).x, landmarks.part(i).y) for i in RIGHT_EYE_INDICES]
            mouth = [(landmarks.part(i).x, landmarks.part(i).y) for i in MOUTH_INDICES]

            left_ear = calculate_ear(left_eye)
            right_ear = calculate_ear(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0
            mar = calculate_mar(mouth)

            details['ear'] = avg_ear
            details['mar'] = mar

            # Blink detection: EAR drops below threshold
            if avg_ear < self.ear_threshold:
                self.eye_closed_frames += 1
                if self.eye_closed_frames >= self.consecutive_frames:
                    self.blink_detected = True
                    details['blink_detected'] = True
            else:
                if self.eye_closed_frames > 0:
                    # Eye reopened after being closed = blink complete
                    if self.eye_closed_frames >= self.consecutive_frames:
                        self.blink_detected = True
                self.eye_closed_frames = 0

            # Mouth open detection
            if mar > self.mar_threshold:
                self.mouth_open_detected = True
                details['mouth_open_detected'] = True

        # Determine liveness
        is_live = True
        reason = "Face detected"

        if self.blink_required and not self.blink_detected:
            is_live = False
            reason = "No blink detected. Please blink your eyes."

        if self.mouth_open_required and not self.mouth_open_detected:
            is_live = False
            reason = "Please open your mouth slightly."

        # Texture analysis: detect printed photos (lower variance)
        face_region = self._extract_face_region(img, faces[0])
        if face_region is not None:
            laplacian_var = cv2.Laplacian(face_region, cv2.CV_64F).var()
            details['texture_variance'] = laplacian_var
            # Real faces typically have higher texture variance than photos
            if laplacian_var < 50:
                is_live = False
                reason = "Possible photo/spoof detected (low texture variance)."

        return is_live, reason, details

    def _fallback_liveness(self, image_path):
        """Fallback liveness detection without dlib"""
        img = cv2.imread(image_path)
        if img is None:
            return False, "Could not read image", {}

        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Texture analysis using Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Check for face using Haar cascade
        face_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        details = {
            'texture_variance': laplacian_var,
            'faces_found': len(faces),
            'method': 'fallback'
        }

        if len(faces) == 0:
            return False, "No face detected", details

        # Low variance suggests flat image (photo/screen)
        if laplacian_var < 100:
            return False, "Possible photo/spoof detected (low texture variance).", details

        return True, "Basic liveness check passed", details

    def _extract_face_region(self, img, face_rect):
        """Extract face region from dlib rectangle"""
        x, y, w, h = face_rect.left(), face_rect.top(), face_rect.width(), face_rect.height()
        x = max(0, x)
        y = max(0, y)
        return img[y:y+h, x:x+w]

    def reset(self):
        """Reset liveness state for new session"""
        self.blink_detected = False
        self.mouth_open_detected = False
        self.eye_closed_frames = 0
        self.liveness_confirmed = False
        self.frame_buffer = []

# Initialize liveness detector
liveness_detector = LivenessDetector()

# ============== FLASK APP SETUP ==============
app = flask.Flask(__name__)
app.secret_key = os.urandom(24)  # More secure secret key

model = None
user_db = None
IMAGE_SAVE_PATH = './images'

# for detecting the face boundary
face_cascade = cv2.CascadeClassifier('haarcascades/haarcascade_frontalface_default.xml')

# ============== CUSTOM LOSS ==============
def triplet_loss(y_true, y_pred, alpha = 0.2):
    anchor, positive, negative = y_pred[0], y_pred[1], y_pred[2]
    pos_dist = tf.reduce_sum( tf.square(tf.subtract(y_pred[0], y_pred[1])) )
    neg_dist = tf.reduce_sum( tf.square(tf.subtract(y_pred[0], y_pred[2])) )
    basic_loss = pos_dist - neg_dist + alpha
    loss = tf.maximum(basic_loss, 0.0)
    return loss

# ============== FACE DETECTION ==============
def face_present(image_path):
    """Check if face is present in image and save cropped version"""
    img = cv2.imread(image_path, -1)
    save_loc = 'saved_image/new.jpg'
    face_present_flag = False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # required region for the face
        roi_color = img[y-90:y+h+70, x-50:x+w+50]

        # crop to 96 X 96, required by the model
        roi_color = cv2.resize(roi_color, (96, 96))
        # save the detected face
        cv2.imwrite(save_loc, roi_color)
        face_present_flag = True

        # draw a rectangle bounding the face and save it
        roi = img[y-90:y+h+70, x-50:x+w+50]
        cv2.rectangle(img, (x-10, y-70),
                    (x+w+20, y+h+40), (15, 175, 61), 4)
        cv2.imwrite('static/saved_images/bounded.jpg', img)

    return face_present_flag

# ============== MODEL LOADING ==============
def load_FRmodel():
    global model
    model = load_model('models/model.h5', custom_objects={'triplet_loss': triplet_loss})
    model.summary()

def ini_user_database():
    global user_db
    if os.path.exists('database/user_dict.pickle'):
        with open('database/user_dict.pickle', 'rb') as handle:
            user_db = pickle.load(handle)
    else:
        user_db = defaultdict(dict)
    return user_db

# ============== FACE RECOGNITION ==============
def face_recognition(encoding, database, model, threshold=0.6):
    min_dist = 99999
    authenticate = False
    identity = 'Unknown Person'

    for email in database.keys():
        dist = np.linalg.norm(np.subtract(database[email]['encoding'], encoding))
        if dist < min_dist:
            min_dist = dist
            identity = email

    if min_dist > threshold:
        print("User not in the database.")
        identity = 'Unknown Person'
        authenticate = False
    else:
        print("Hi! " + str(identity) + ", L2 distance: " + str(min_dist))
        authenticate = True

    return min_dist, identity, authenticate

# ============== FACE ENCODING ==============
def add_face():
    data = {"face_present": False}
    encoding = None
    valid_face = face_present('saved_image/new.jpg')

    if valid_face:
        encoding = img_to_encoding('saved_image/new.jpg', model)
        data['face_present'] = True
    else:
        data['face_present'] = False
        print('No subject detected !')

    return data, encoding

# ============== ROUTES ==============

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

    # Rate limiting check
    if not login_limiter.is_allowed(client_ip):
        flash('Too many login attempts. Please try again later.')
        return login()

    POST_USERNAME = str(request.form['exampleInputEmail1'])
    POST_PASSWORD = str(request.form['exampleInputPassword1'])

    Session = sessionmaker(bind=engine)
    s = Session()
    query = s.query(User).filter(User.username.in_([POST_USERNAME]), User.password.in_([POST_PASSWORD]) )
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

    # Rate limiting check
    if not signup_limiter.is_allowed(client_ip):
        return flask.jsonify({
            'registration': False, 
            'face_present': False, 
            'duplicate': False,
            'error': 'Too many signup attempts. Please try again in 5 minutes.'
        })

    user_status = {'registration': False, 'face_present': False, 'duplicate':False}

    if flask.request.method == "POST":
        POST_USERNAME = str(request.form['email'])
        POST_PASSWORD = str(request.form['pass'])
        NAME = str(request.form['name'])

        if POST_USERNAME not in user_db.keys():
            if flask.request.files.get("image"):
                image = flask.request.files["image"].read()
                image = np.array(Image.open(io.BytesIO(image)))
                cv2.imwrite('saved_image/new.jpg',
                            cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

                # LIVENESS CHECK for signup
                is_live, reason, details = liveness_detector.detect_liveness('saved_image/new.jpg')

                if not is_live:
                    user_status['face_present'] = False
                    user_status['error'] = reason
                    user_status['liveness_details'] = details
                    return flask.jsonify(user_status)

                data, encoding = add_face()
                user_status['face_present'] = data['face_present']
                user_status['liveness'] = details
            else:
                user_status['face_present'] = False

            if data['face_present']:
                Session = sessionmaker(bind=engine)
                s = Session()
                user_db[POST_USERNAME]['encoding'] = encoding
                user_db[POST_USERNAME]['name'] = NAME

                with open('database/user_dict.pickle', 'wb') as handle:
                    pickle.dump(user_db, handle, protocol=pickle.HIGHEST_PROTOCOL)
                print('User ' + POST_USERNAME + ' added successfully')

                user = User(POST_USERNAME, POST_PASSWORD)
                s.add(user)
                s.commit()

                user_status['registration'] = True
                session['logged_in'] = True
                session['user_email'] = POST_USERNAME
        else:
            user_status['duplicate'] = True

    return flask.jsonify(user_status)


@app.route("/predict", methods=["POST"])
def predict():
    client_ip = request.remote_addr

    # Rate limiting check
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

            # ============== LIVENESS DETECTION ==============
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

            # Proceed with face recognition
            valid_face = face_present('saved_image/new.jpg')

            if valid_face:
                encoding = img_to_encoding('saved_image/new.jpg', model)
                min_dist, identity, authenticate = face_recognition(
                                                    encoding, user_db, model, threshold=0.9)

                data["min_dist"] = str(min_dist)
                data['email'] = identity
                if identity != 'Unknown Person':
                    data['name'] = user_db[identity]['name']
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

        # Session management
        if data['authenticate']:
            session['logged_in'] = True
            session['user_email'] = data.get('email', '')
        else:
            flash('Unknown Person!')

    data['rate_limit_remaining'] = predict_limiter.get_remaining(client_ip)
    return flask.jsonify(data)


@app.route('/liveness_status')
def liveness_status():
    """Get current liveness detection status"""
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
    """Reset liveness state for new attempt"""
    liveness_detector.reset()
    return flask.jsonify({'status': 'reset'})


# first load the model and then start the server
if __name__ == "__main__":
    print("** Starting Flask server.........Please wait until the server starts ")
    print('Loading the Neural Network......\n')
    load_FRmodel()
    print('Model loaded..............')
    ini_user_database()
    print('Database loaded...........')

    # Ensure directories exist
    os.makedirs('saved_image', exist_ok=True)
    os.makedirs('static/saved_images', exist_ok=True)
    os.makedirs('database', exist_ok=True)

    if not DLIB_AVAILABLE or liveness_detector.predictor is None:
        print("\n" + "="*60)
        print("IMPORTANT: For full liveness detection, install dlib and download:")
        print("  pip install dlib")
        print("  wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print("  bunzip2 shape_predictor_68_face_landmarks.dat.bz2")
        print("="*60 + "\n")

    app.run(host='0.0.0.0', port=5000, debug=True)
