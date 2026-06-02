#!/usr/bin/env python3
"""
Setup script for Facial Authentication System with Liveness Detection
Run this to install dependencies and download required models.
"""

import os
import sys
import subprocess
import urllib.request
import bz2

def run_command(cmd, description):
    print(f"\n{'='*60}")
    print(f"{description}")
    print(f"{'='*60}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"WARNING: {description} failed")
        print(result.stderr)
        return False
    print(result.stdout)
    return True

def download_file(url, filename):
    if os.path.exists(filename):
        print(f"{filename} already exists, skipping download.")
        return True

    print(f"Downloading {filename}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"Downloaded {filename} successfully!")
        return True
    except Exception as e:
        print(f"Failed to download {filename}: {e}")
        return False

def main():
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║     Facial Authentication System - Setup Script            ║
    ║     Task 4: Liveness Detection + Rate Limiting               ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    # Check Python version
    if sys.version_info < (3, 6):
        print("ERROR: Python 3.6+ required")
        sys.exit(1)

    # Install Python dependencies
    dependencies = [
        "flask",
        "keras",
        "tensorflow",
        "opencv-python",
        "numpy",
        "pillow",
        "sqlalchemy",
        "dlib"
    ]

    print("\nInstalling Python dependencies...")
    for dep in dependencies:
        run_command(f"pip install {dep}", f"Installing {dep}")

    # Create necessary directories
    dirs = ['saved_image', 'static/saved_images', 'database', 'models', 'haarcascades']
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Created directory: {d}")

    # Download dlib shape predictor
    predictor_url = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
    predictor_bz2 = "shape_predictor_68_face_landmarks.dat.bz2"
    predictor_dat = "shape_predictor_68_face_landmarks.dat"

    if download_file(predictor_url, predictor_bz2):
        if not os.path.exists(predictor_dat):
            print("Extracting shape predictor...")
            with bz2.BZ2File(predictor_bz2) as fr, open(predictor_dat, "wb") as fw:
                fw.write(fr.read())
            print(f"Extracted {predictor_dat}")

    # Download Haar cascade if not present
    if not os.path.exists('haarcascades/haarcascade_frontalface_default.xml'):
        haar_url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        download_file(haar_url, 'haarcascades/haarcascade_frontalface_default.xml')

    # Initialize database
    if os.path.exists('initialize_db.py'):
        print("\nInitializing database...")
        run_command("python initialize_db.py", "Database initialization")

    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║                    Setup Complete!                             ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  Next steps:                                                   ║
    ║  1. Place your FaceNet model.h5 in the models/ folder          ║
    ║  2. Run: python keras_server_enhanced.py                       ║
    ║  3. Open http://localhost:5000 in your browser                 ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

if __name__ == "__main__":
    main()
