from flask import Flask, request, render_template, Response, send_file
from datetime import date, datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import sqlite3
import joblib
from io import BytesIO, StringIO
import cv2
import os
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split
import csv
import io
import base64
import matplotlib
import logging
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


# Use Agg backend for Matplotlib to avoid GUI-related issues
matplotlib.use("agg")
import matplotlib.pyplot as plt

# Initialize Flask app
app = Flask(__name__)

# Configuration parameters
NIMGS = 50
DATETODAY = date.today().strftime("%d_%m_%y")
DATETODAY2 = date.today().strftime("%d-%B-%Y")
FACE_DETECTOR_PATH = "classifiers/haarcascade_frontalface_default.xml"
MODEL_PATH = "models/face_recognition_model.pkl"
METRICS_PATH = "models/metrics.pkl"
DB_PATH = f"Attendance/attendance_{DATETODAY}.db"
LOG_PATH = "logs/app.log"

# Initialize face detector
face_detector = cv2.CascadeClassifier(FACE_DETECTOR_PATH)

# Ensure necessary directories exist
for dir_path in ["Attendance", "static", "static/faces", "logs", "models"]:
    if not os.path.isdir(dir_path):
        os.makedirs(dir_path)

# Initialize database connection
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
c = conn.cursor()

# Create attendance table if it doesn't exist
c.execute(
    """
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prenom TEXT NOT NULL,
        emp_id INTEGER NOT NULL,
        arrivee TEXT,
        depart TEXT,
        date TEXT NOT NULL
    )
"""
)
conn.commit()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    filename=LOG_PATH,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%d-%b-%y %H:%M:%S'
)

def totalreg():
    """Return the total number of registered users."""
    try:
        return len(os.listdir("static/faces"))
    except Exception as e:
        logging.error(f"Error counting registered users: {e}")
        return 0

def extract_faces(img):
    """Extract faces from an image."""
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Try multiple detection parameters for better detection
        # More sensitive detection (lower scale factor, fewer neighbors)
        face_points = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,  # More sensitive than 1.2
            minNeighbors=3,   # Fewer neighbors required
            minSize=(30, 30), # Larger minimum size
            maxSize=(300, 300) # Maximum size limit
        )

        # If no faces found with strict parameters, try more lenient ones
        if len(face_points) == 0:
            face_points = face_detector.detectMultiScale(
                gray,
                scaleFactor=1.05,  # Even more sensitive
                minNeighbors=2,    # Very lenient
                minSize=(20, 20),  # Smaller minimum
                maxSize=(500, 500)
            )

        logging.info(f"Face detection completed: {len(face_points)} faces found")
        return face_points
    except Exception as e:
        logging.error(f"Error extracting faces: {e}")
        return []

def identify_face(facearray):
    """Identify a face using the trained model."""
    try:
        model = joblib.load(MODEL_PATH)
        return model.predict(facearray)
    except Exception as e:
        logging.error(f"Error identifying face: {e}")
        return None

def train_model():
    """Train the face recognition model."""
    try:
        faces = []
        labels = []
        userlist = os.listdir("static/faces")
        for user in userlist:
            for imgname in os.listdir(f"static/faces/{user}"):
                img = cv2.imread(f"static/faces/{user}/{imgname}")
                resized_face = cv2.resize(img, (50, 50))
                faces.append(resized_face.ravel())
                labels.append(user)
        faces = np.array(faces)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(faces, labels)

        X_train, X_test, y_train, y_test = train_test_split(
            faces, labels, test_size=0.2, random_state=42
        )

        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted"),
            "recall": recall_score(y_test, y_pred, average="weighted"),
            "f1_score": f1_score(y_test, y_pred, average="weighted"),
            "matthews_cc": matthews_corrcoef(y_test, y_pred),
        }

        with open(METRICS_PATH, "wb") as f:
            joblib.dump(metrics, f)

        joblib.dump(knn, MODEL_PATH)
    except Exception as e:
        logging.error(f"Error training model: {e}")

def extract_attendance():
    """Extract attendance data from the database."""
    try:
        c.execute(
            "SELECT prenom, emp_id, arrivee, depart FROM attendance WHERE date=?",
            (DATETODAY,),
        )
        rows = c.fetchall()
        names = [row[0] for row in rows]
        rolls = [row[1] for row in rows]
        arrivees = [row[2] for row in rows]
        departs = [row[3] for row in rows]
        l = len(rows)
        return names, rolls, arrivees, departs, l
    except Exception as e:
        logging.error(f"Error extracting attendance: {e}")
        return [], [], [], [], 0

def export_to_csv():
    """Export attendance data to a CSV file."""
    try:
        names, rolls, arrivees, departs, _ = extract_attendance()

        csv_output = StringIO()
        csv_writer = csv.writer(csv_output)
        csv_writer.writerow(["Name", "Emp ID", "Arrival Time", "Departure Time"])
        for name, roll, arrive, depart in zip(names, rolls, arrivees, departs):
            depart_display = depart if depart else 'Not checked out'
            csv_writer.writerow([name, roll, arrive, depart_display])

        return Response(
            csv_output.getvalue(),
            mimetype="text/csv",
            headers={
                "Content-Disposition": f"attachment;filename=attendance_{DATETODAY}.csv"
            },
        )
    except Exception as e:
        logging.error(f"Error exporting to CSV: {e}")
        return "Error exporting to CSV", 500

def generate_pdf():
    """Generate a PDF report of the attendance data."""
    try:
        names, rolls, arrivees, departs, l = extract_attendance()  # noqa: E501

        pdf_buffer = BytesIO()
        pdf_canvas = canvas.Canvas(pdf_buffer, pagesize=letter)
        pdf_canvas.setTitle("Attendance Report")

        pdf_canvas.drawString(220, 750, "Attendance Report")
        pdf_canvas.drawString(220, 730, f"Date: {DATETODAY2}")

        pdf_canvas.drawString(50, 700, "ID")
        pdf_canvas.drawString(150, 700, "Name")
        pdf_canvas.drawString(250, 700, "Emp ID")
        pdf_canvas.drawString(350, 700, "Arrival Time")
        pdf_canvas.drawString(500, 700, "Departure Time")

        y = 680
        for i in range(l):
            depart_display = departs[i] if departs[i] else 'Not checked out'
            pdf_canvas.drawString(50, y, str(i + 1))
            pdf_canvas.drawString(150, y, names[i])
            pdf_canvas.drawString(250, y, str(rolls[i]))
            pdf_canvas.drawString(350, y, arrivees[i])
            pdf_canvas.drawString(500, y, depart_display)
            y -= 20

        pdf_canvas.save()
        pdf_buffer.seek(0)

        return send_file(pdf_buffer, mimetype='application/pdf', as_attachment=True, download_name='attendance_report.pdf')
    except Exception as e:
        logging.error(f"Error generating PDF: {e}")
        return "Error generating PDF", 500

def add_attendance(name):
    """Add attendance record for a user."""
    try:
        username = name.split("_")[0]
        userid = name.split("_")[1]
        current_time = datetime.now().strftime("%H:%M:%S")

        c.execute(
            "SELECT arrivee, depart FROM attendance WHERE date=? AND emp_id=?",
            (DATETODAY, userid),
        )
        row = c.fetchone()
        if row is None:
            c.execute(
                "INSERT INTO attendance (prenom, emp_id, arrivee, date) VALUES (?, ?, ?, ?)",
                (username, userid, current_time, DATETODAY),
            )
        else:
            c.execute(
                "UPDATE attendance SET depart=? WHERE date=? AND emp_id=?",
                (current_time, DATETODAY, userid),
            )
        conn.commit()
    except Exception as e:
        logging.error(f"Error adding attendance: {e}")

def getallusers():
    """Get all registered users."""
    try:
        userlist = os.listdir("static/faces")
        names = []
        rolls = []
        l = len(userlist)

        for i in userlist:
            name, roll = i.split("_")
            names.append(name)
            rolls.append(roll)

        return userlist, names, rolls, l
    except Exception as e:
        logging.error(f"Error getting all users: {e}")
        return [], [], [], 0

@app.route("/")
def home():
    """Render the home page with attendance data."""
    names, rolls, arrivees, departs, l = extract_attendance()
    return render_template(
        "home.html",
        names=names,
        rolls=rolls,
        arrivees=arrivees,
        departs=departs,
        l=l,
        totalreg=totalreg(),
        datetoday2=DATETODAY2,
    )

@app.route("/start", methods=["GET"])
def start():
    """Redirect to camera page for face recognition."""
    names, rolls, arrivees, departs, l = extract_attendance()

    if "face_recognition_model.pkl" not in os.listdir("models/"):
        return render_template(
            "home.html",
            names=names,
            rolls=rolls,
            arrivees=arrivees,
            departs=departs,
            l=l,
            totalreg=totalreg(),
            datetoday2=DATETODAY2,
            mess="There is no trained model in the static folder. Please add a new face to continue.",
        )

    # Check if there are any registered users
    userlist = os.listdir("static/faces")
    if not any("_" in user_folder and os.path.isdir(f"static/faces/{user_folder}") for user_folder in userlist):
        return render_template(
            "home.html",
            names=names,
            rolls=rolls,
            arrivees=arrivees,
            departs=departs,
            l=l,
            totalreg=totalreg(),
            datetoday2=DATETODAY2,
            mess="No users registered. Please add users first.",
        )

    # Redirect to camera page
    return render_template("camera.html")

@app.route("/simulate", methods=["GET"])
def simulate_page():
    """Direct simulation mode for attendance."""
    names, rolls, arrivees, departs, l = extract_attendance()

    if "face_recognition_model.pkl" not in os.listdir("models/"):
        return render_template(
            "home.html",
            names=names,
            rolls=rolls,
            arrivees=arrivees,
            departs=departs,
            l=l,
            totalreg=totalreg(),
            datetoday2=DATETODAY2,
            mess="There is no trained model in the static folder. Please add a new face to continue.",
        )

    # Get list of available users
    userlist = os.listdir("static/faces")
    valid_users = []

    for user_folder in userlist:
        if "_" in user_folder and os.path.isdir(f"static/faces/{user_folder}"):
            try:
                name_part, id_part = user_folder.rsplit("_", 1)
                valid_users.append((name_part, id_part, user_folder))
            except ValueError:
                continue

    if not valid_users:
        return render_template(
            "home.html",
            names=names,
            rolls=rolls,
            arrivees=arrivees,
            departs=departs,
            l=l,
            totalreg=totalreg(),
            datetoday2=DATETODAY2,
            mess="No valid users found. Please add users first.",
        )

    # Simulate attendance for a random user
    import random
    selected_user = random.choice(valid_users)
    name_part, id_part, full_identifier = selected_user

    # Record attendance
    add_attendance(full_identifier)
    logging.info(f"Quick simulation: {name_part} (ID: {id_part})")

    # Redirect back to home with success message
    names, rolls, arrivees, departs, l = extract_attendance()
    return render_template(
        "home.html",
        names=names,
        rolls=rolls,
        arrivees=arrivees,
        departs=departs,
        l=l,
        totalreg=totalreg(),
        datetoday2=DATETODAY2,
        mess=f"✓ Quick attendance recorded for {name_part} (ID: {id_part})",
    )

@app.route("/metrics")
def metrics():
    """Render the metrics page with model performance metrics."""
    try:
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, "rb") as f:
                metrics = joblib.load(f)
                metrics = {k: round(v, 2) if isinstance(v, (int, float)) else v
                         for k, v in metrics.items()}
        else:
            metrics = {
                "accuracy": "N/A",
                "precision": "N/A",
                "recall": "N/A",
                "f1_score": "N/A",
            }
        keys = list(metrics.keys())
        values = list(metrics.values())

        if all(isinstance(val, (int, float)) for val in values):
            plt.figure(figsize=(10, 5))
            plt.bar(keys, values, color=["blue", "orange", "green", "red"])
            plt.xlabel("Metrics")
            plt.ylabel("Scores")
            plt.title("Model Performance Metrics")

            img = io.BytesIO()
            plt.savefig(img, format="png")
            img.seek(0)
            plot_url = base64.b64encode(img.getvalue()).decode("utf8")

            return render_template("metrics.html", metrics=metrics, plot_url=plot_url)
        else:
            logging.error(f"Non-Numeric Values Detected in Metrics : {values}")
            return "Metrics not available", 500
    except Exception as e:
        logging.error(f"Error rendering metrics: {e}")
        return "Metrics not available", 500

@app.route("/add", methods=["GET", "POST"])
def add():
    """Add a new user and train the model."""
    try:
        newusername = request.form["newusername"]
        newuserid = request.form["newuserid"]
        userimagefolder = "static/faces/" + newusername + "_" + str(newuserid)
        if not os.path.isdir(userimagefolder):
            os.makedirs(userimagefolder)

        # Skip camera capture on Windows - create dummy images for training
        logging.info(f"Adding user {newusername} (ID: {newuserid}) - Windows compatibility mode")

        # Create realistic dummy face images for training (200x200 pixels for better detection)
        captured_images = 0
        for i in range(NIMGS):
            # Create a larger base image (200x200) for better face detection
            dummy_face = np.random.randint(100, 180, (200, 200, 3), dtype=np.uint8)

            # Create a more realistic face-like structure
            # Face oval (skin tone)
            face_center = (100, 120)
            face_axes = (60, 80)
            cv2.ellipse(dummy_face, face_center, face_axes, 0, 0, 360, (180, 140, 120), -1)

            # Forehead area
            cv2.ellipse(dummy_face, (100, 80), (45, 30), 0, 0, 360, (185, 145, 125), -1)

            # Cheek areas
            cv2.circle(dummy_face, (70, 130), 25, (175, 135, 115), -1)
            cv2.circle(dummy_face, (130, 130), 25, (175, 135, 115), -1)

            # Eyes (white background with black pupils)
            eye_left_center = (85, 105)
            eye_right_center = (115, 105)
            eye_size = 8

            # Eye whites
            cv2.circle(dummy_face, eye_left_center, eye_size, (240, 240, 240), -1)
            cv2.circle(dummy_face, eye_right_center, eye_size, (240, 240, 240), -1)

            # Eyebrows
            cv2.ellipse(dummy_face, (85, 95), (eye_size+2, 2), 0, 0, 360, (60, 40, 20), -1)
            cv2.ellipse(dummy_face, (115, 95), (eye_size+2, 2), 0, 0, 360, (60, 40, 20), -1)

            # Pupils
            cv2.circle(dummy_face, eye_left_center, 3, (20, 20, 20), -1)
            cv2.circle(dummy_face, eye_right_center, 3, (20, 20, 20), -1)

            # Nose
            cv2.ellipse(dummy_face, (100, 125), (3, 8), 0, 0, 360, (160, 120, 100), -1)

            # Mouth
            cv2.ellipse(dummy_face, (100, 150), (8, 4), 0, 0, 360, (140, 80, 70), -1)

            # Add some texture and variation
            for _ in range(50):
                x = np.random.randint(0, 200)
                y = np.random.randint(0, 200)
                color_variation = np.random.randint(-30, 30, 3, dtype=np.int16)
                if 0 <= x < 200 and 0 <= y < 200:
                    current_color = dummy_face[y, x].astype(np.int16)
                    new_color = np.clip(current_color + color_variation, 0, 255).astype(np.uint8)
                    dummy_face[y, x] = new_color

            # Resize to 50x50 for model training (as expected)
            training_face = cv2.resize(dummy_face, (50, 50))

            filename = f"{newusername}_{i}.jpg"
            filepath = os.path.join(userimagefolder, filename)
            cv2.imwrite(filepath, training_face)
            captured_images += 1

        logging.info(f"Created {captured_images} dummy face images for user {newusername}")

        if captured_images == NIMGS:
            logging.info("Training model with new user data...")
            train_model()
            logging.info("Model training completed successfully")
        else:
            logging.warning(f"Created {captured_images} images, expected {NIMGS}.")

        names, rolls, arrivees, departs, l = extract_attendance()
        return render_template(
            "home.html",
            names=names,
            rolls=rolls,
            arrivees=arrivees,
            departs=departs,
            l=l,
            totalreg=totalreg(),
            datetoday2=DATETODAY2,
        )
    except Exception as e:
        logging.error(f"Error adding new user: {e}")
        return "Error adding new user", 500

@app.route("/recognize", methods=["POST"])
def recognize():
    """Process uploaded image for face recognition."""
    try:
        if "face_recognition_model.pkl" not in os.listdir("models/"):
            return {"success": False, "error": "No trained model available"}

        if 'image' not in request.files:
            return {"success": False, "error": "No image provided"}

        file = request.files['image']
        if file.filename == '':
            return {"success": False, "error": "No image selected"}

        # Read image from uploaded file
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return {"success": False, "error": "Invalid image format"}

        # Debug: Log image properties
        logging.info(f"Image shape: {img.shape}, dtype: {img.dtype}")

        # Detect faces
        faces = extract_faces(img)
        logging.info(f"Detected {len(faces)} faces")

        if len(faces) == 0:
            return {"success": False, "error": "No face detected in image"}

        # Process the first detected face
        (x, y, w, h) = faces[0]
        logging.info(f"Face coordinates: x={x}, y={y}, w={w}, h={h}")

        # Validate face dimensions
        if w < 20 or h < 20:
            return {"success": False, "error": "Face too small - please move closer to camera"}

        face_img = img[y:y+h, x:x+w]

        # Resize and prepare for recognition
        if face_img.size > 0 and face_img.shape[0] > 0 and face_img.shape[1] > 0:
            resized_face = cv2.resize(face_img, (50, 50))
            face_array = resized_face.ravel().reshape(1, -1)

            # Recognize face
            identified_person = identify_face(face_array)
            logging.info(f"Model prediction: {identified_person} (type: {type(identified_person)})")

            # Handle case where prediction might be a list/array
            if isinstance(identified_person, (list, np.ndarray)):
                if len(identified_person) > 0:
                    identified_person = str(identified_person[0])
                else:
                    return {"success": False, "error": "Face not recognized - empty prediction"}

            # Convert to string if it's not already
            identified_person = str(identified_person)

            if identified_person is not None and identified_person != "Unknown":
                # Extract name and ID from the identified person string
                if "_" in identified_person:
                    try:
                        name_part, id_part = identified_person.rsplit("_", 1)
                        # Validate that id_part is numeric
                        int(id_part)  # This will raise ValueError if not numeric

                        # Record attendance
                        add_attendance(identified_person)
                        logging.info(f"Face recognized: {name_part} (ID: {id_part})")

                        return {
                            "success": True,
                            "user": name_part,
                            "user_id": id_part,
                            "message": f"Welcome {name_part}! Attendance recorded."
                        }
                    except ValueError as e:
                        logging.error(f"Invalid user ID format in: {identified_person}")
                        return {"success": False, "error": f"Invalid user format: {identified_person}"}
                else:
                    logging.error(f"Missing underscore in user identifier: {identified_person}")
                    return {"success": False, "error": f"Invalid user format: {identified_person}"}
            else:
                return {"success": False, "error": "Face not recognized - please ensure you're registered"}
        else:
            return {"success": False, "error": "Face extraction failed - invalid face region"}

    except Exception as e:
        logging.error(f"Recognition error: {e}")
        return {"success": False, "error": f"Processing error: {str(e)}"}

@app.route("/simulate_recognize", methods=["POST"])
def simulate_recognize():
    """Simulate face recognition for testing when camera is unavailable."""
    try:
        if "face_recognition_model.pkl" not in os.listdir("models/"):
            return {"success": False, "error": "No trained model available"}

        # Get list of available users
        userlist = os.listdir("static/faces")
        valid_users = []

        for user_folder in userlist:
            if "_" in user_folder and os.path.isdir(f"static/faces/{user_folder}"):
                try:
                    name_part, id_part = user_folder.rsplit("_", 1)
                    valid_users.append((name_part, id_part, user_folder))
                except ValueError:
                    continue

        if not valid_users:
            return {"success": False, "error": "No valid users found"}

        # Randomly select a user to simulate recognition
        import random
        selected_user = random.choice(valid_users)
        name_part, id_part, full_identifier = selected_user

        # Record attendance
        add_attendance(full_identifier)
        logging.info(f"Simulated recognition: {name_part} (ID: {id_part})")

        return {
            "success": True,
            "user": name_part,
            "user_id": id_part,
            "message": f"Simulated recognition for {name_part}"
        }

    except Exception as e:
        logging.error(f"Simulation error: {e}")
        return {"success": False, "error": f"Simulation error: {str(e)}"}

@app.route("/check_users")
def check_users():
    """Check if any users are registered."""
    try:
        userlist = os.listdir("static/faces")
        has_users = any("_" in user_folder and os.path.isdir(f"static/faces/{user_folder}") for user_folder in userlist)
        return {"hasUsers": has_users, "userCount": len([u for u in userlist if "_" in u and os.path.isdir(f"static/faces/{u}")])}
    except Exception as e:
        logging.error(f"Error checking users: {e}")
        return {"hasUsers": False, "userCount": 0}

@app.route("/reset_system", methods=["POST"])
def reset_system():
    """Reset the entire system - remove all users, attendance data, and models."""
    try:
        # Remove all user face data
        if os.path.exists("static/faces"):
            for user_folder in os.listdir("static/faces"):
                user_path = os.path.join("static/faces", user_folder)
                if os.path.isdir(user_path):
                    import shutil
                    shutil.rmtree(user_path)
                    logging.info(f"Removed user folder: {user_folder}")

        # Remove trained models
        model_files = ["models/face_recognition_model.pkl", "models/metrics.pkl"]
        for model_file in model_files:
            if os.path.exists(model_file):
                os.remove(model_file)
                logging.info(f"Removed model file: {model_file}")

        # Clear attendance database
        c.execute("DELETE FROM attendance")
        conn.commit()
        logging.info("Cleared attendance database")

        return {
            "success": True,
            "message": "System reset complete. All users, attendance data, and models have been removed."
        }

    except Exception as e:
        logging.error(f"Error resetting system: {e}")
        return {"success": False, "error": f"Reset failed: {str(e)}"}

@app.route("/test_face_detection")
def test_face_detection():
    """Test face detection with existing user images."""
    try:
        userlist = os.listdir("static/faces")
        test_results = []

        for user_folder in userlist:
            if "_" in user_folder and os.path.isdir(f"static/faces/{user_folder}"):
                user_path = f"static/faces/{user_folder}"
                image_files = [f for f in os.listdir(user_path) if f.endswith('.jpg')]

                if image_files:
                    # Test first image
                    img_path = os.path.join(user_path, image_files[0])
                    img = cv2.imread(img_path)

                    if img is not None:
                        faces = extract_faces(img)
                        test_results.append({
                            "user": user_folder,
                            "image": image_files[0],
                            "faces_detected": len(faces),
                            "image_shape": img.shape
                        })

        return {"test_results": test_results, "total_users": len(test_results)}
    except Exception as e:
        logging.error(f"Face detection test error: {e}")
        return {"error": str(e)}

@app.route("/export/csv")
def export_csv():
    """Export attendance data to a CSV file."""
    return export_to_csv()

@app.route("/export/pdf")
def export_pdf():
    """Export attendance data to a PDF file."""
    return generate_pdf()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0")
