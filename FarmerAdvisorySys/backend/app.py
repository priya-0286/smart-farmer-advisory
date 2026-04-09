import sqlite3
from flask import Flask, render_template, request, redirect, session, flash
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os
import re
from werkzeug.security import generate_password_hash, check_password_hash
from difflib import get_close_matches
# =======================
# FLASK APP
# =======================
app = Flask(__name__)
app.secret_key = "smartfarmersecret"

# =======================
# DATABASE SETUP
# =======================
DB_FILE = "users.db"

def create_users_table():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

create_users_table()

def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

# =======================
# LOAD MODELS
# =======================
crop_model = pickle.load(open('crop_model.pkl', 'rb'))
scaler = pickle.load(open('crop_scaler.pkl', 'rb'))
print("✅ Crop model loaded")

disease_model = load_model('disease_model.h5')
print("✅ Disease model loaded")

chatbot_model = pickle.load(open('chatbot_model.pkl', 'rb'))
chatbot_vectorizer = pickle.load(open('chatbot_vectorizer.pkl', 'rb'))
print("✅ Chatbot loaded")

# =======================
# PATHS
# =======================
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DATASET_PATH = 'BCDD/train'

disease_classes = sorted([
    d for d in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, d))
])

CROP_CLASSES = {
    "Tomato": [c for c in disease_classes if c.startswith("Tomato")],
    "Potato": [c for c in disease_classes if c.startswith("Potato")],
    "Rice":   [c for c in disease_classes if c.startswith("Rice")],
    "Corn":   [c for c in disease_classes if c.startswith("Corn")],
    "Wheat":  [c for c in disease_classes if c.startswith("Wheat")]
}

# =======================
# DISEASE TREATMENT DATA
# =======================
DISEASE_SOLUTIONS = {
    "Tomato___Bacterial_spot": {
        "fertilizer": "Copper Oxychloride (2g per litre water)",
        "organic": "Neem oil spray every 7 days",
        "prevention": "Remove infected leaves; avoid overhead watering",
        "pesticide": "Streptomycin bactericide spray"
    },
    "Tomato___Early_blight": {
        "fertilizer": "Mancozeb fungicide (2.5g per litre water)",
        "organic": "Compost tea spray weekly",
        "prevention": "Maintain proper plant spacing",
        "pesticide": "Chlorothalonil fungicide"
    },
    "Tomato___Late_blight": {
        "fertilizer": "Metalaxyl + Mancozeb (2g per litre)",
        "organic": "Garlic extract spray",
        "prevention": "Avoid excess moisture",
        "pesticide": "Ridomil Gold fungicide"
    },
    "Tomato___Leaf_Mold": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Neem extract spray",
        "prevention": "Ensure proper ventilation",
        "pesticide": "Chlorothalonil fungicide"
    },
    "Tomato___Septoria_leaf_spot": {
        "fertilizer": "Potassium rich fertilizer",
        "organic": "Compost tea spray",
        "prevention": "Remove infected leaves",
        "pesticide": "Mancozeb fungicide"
    },
    "Tomato___Spider_mites_Two_spotted_spider_mite": {
        "fertilizer": "Nitrogen balanced fertilizer",
        "organic": "Neem oil spray",
        "prevention": "Remove affected leaves",
        "pesticide": "Abamectin spray"
    },
    "Tomato___Target_Spot": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Garlic extract spray",
        "prevention": "Remove infected leaves",
        "pesticide": "Chlorothalonil fungicide"
    },
    "Tomato___Yellow_Leaf_Curl_Virus": {
        "fertilizer": "Nitrogen balanced fertilizer",
        "organic": "Neem leaf extract spray",
        "prevention": "Control whitefly population",
        "pesticide": "Imidacloprid insecticide"
    },
    "Potato___Early_blight": {
        "fertilizer": "Mancozeb fungicide spray",
        "organic": "Neem oil treatment",
        "prevention": "Use certified healthy seeds",
        "pesticide": "Chlorothalonil fungicide"
    },
    "Potato___Late_blight": {
        "fertilizer": "Metalaxyl + Mancozeb spray",
        "organic": "Baking soda spray",
        "prevention": "Remove infected plants quickly",
        "pesticide": "Ridomil Gold fungicide"
    },
    "Potato___Healthy": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Regular compost",
        "prevention": "Crop rotation",
        "pesticide": "None"
    },
    "Rice___Brown_spot": {
        "fertilizer": "Apply Potassium fertilizer",
        "organic": "Cow dung compost spray",
        "prevention": "Maintain balanced soil nutrients",
        "pesticide": "Mancozeb fungicide"
    },
    "Rice___Leaf_blast": {
        "fertilizer": "Nitrogen balanced fertilizer",
        "organic": "Neem leaf extract spray",
        "prevention": "Use resistant rice variety",
        "pesticide": "Tricyclazole fungicide"
    },
    "Rice___Healthy": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Compost application",
        "prevention": "Maintain proper water level",
        "pesticide": "None"
    },
    "Corn___Common_rust": {
        "fertilizer": "Nitrogen balanced fertilizer",
        "organic": "Neem oil spray",
        "prevention": "Plant resistant varieties",
        "pesticide": "Propiconazole fungicide"
    },
    "Corn___Northern_Leaf_Blight": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Neem extract spray",
        "prevention": "Use certified seeds",
        "pesticide": "Azoxystrobin fungicide"
    },
    "Corn___Healthy": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Regular compost",
        "prevention": "Crop rotation",
        "pesticide": "None"
    },
    "Wheat___Rust": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Neem extract spray",
        "prevention": "Use resistant wheat varieties",
        "pesticide": "Tebuconazole fungicide"
    },
    "Wheat___Healthy": {
        "fertilizer": "Balanced NPK fertilizer",
        "organic": "Compost application",
        "prevention": "Crop rotation",
        "pesticide": "None"
    }
}

# =======================
# CHATBOT FUNCTION
# =======================
def chatbot_response(user_input):
    X = chatbot_vectorizer.transform([user_input.lower()])
    intent = chatbot_model.predict(X)[0]

    if intent == "greeting":
        return "Hello Farmer 👋 I am AgroBot."

    elif intent == "crop":
        numbers = re.findall(r'\d+\.?\d*', user_input)
        if len(numbers) == 7:
            try:
                data = np.array(list(map(float, numbers))).reshape(1,-1)
                scaled = scaler.transform(data)
                crop = crop_model.predict(scaled)[0]
                return f"✅ Recommended Crop: {crop}"
            except:
                return "Error processing soil data."
        else:
            return "Provide 7 values: N P K Temperature Humidity pH Rainfall"

    elif intent == "disease":
        return "Go to Disease Prediction page and upload leaf image."

    elif intent == "scheme":
        return "Visit Schemes page."

    else:
        return "Sorry I didn't understand."

# =======================
# AUTH ROUTES
# =======================
@app.route('/register', methods=['GET','POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password_raw = request.form.get('password')

        if not name or not email or not password_raw:
            flash("Fill all fields")
            return redirect('/register')

        password = generate_password_hash(password_raw)
        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO users (name,email,password) VALUES (?,?,?)",
                (name,email,password)
            )
            conn.commit()
            flash("Registration successful")
            return redirect('/login')
        except sqlite3.IntegrityError:
            flash("Email already exists")
        finally:
            conn.close()

    return render_template('register.html')


@app.route('/login', methods=['GET','POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password_raw = request.form.get('password')
        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()
        conn.close()
        if user and check_password_hash(user['password'], password_raw):
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            return redirect('/')
        flash("Invalid login")
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect('/login')

# =======================
# PROFILE (ROBUST)
# =======================
@app.route('/profile', methods=['GET', 'POST'])
def profile():
    if "user_id" not in session:
        flash("Please login first!")
        return redirect('/login')

    conn = get_db()
    user_row = conn.execute(
        "SELECT * FROM users WHERE id = ?",
        (session['user_id'],)
    ).fetchone()

    if not user_row:
        conn.close()
        flash("User not found!")
        session.clear()
        return redirect('/login')

    user = dict(user_row)  # Convert to dict for template

    if request.method == 'POST':
        new_name = request.form.get('name')
        new_password = request.form.get('new_password')

        if not new_name or new_name.strip() == "":
            flash("Name cannot be empty")
            return redirect('/profile')

        try:
            # Update name
            conn.execute(
                "UPDATE users SET name = ? WHERE id = ?",
                (new_name.strip(), session['user_id'])
            )

            # Update password if provided
            if new_password and new_password.strip() != "":
                hashed_password = generate_password_hash(new_password.strip())
                conn.execute(
                    "UPDATE users SET password = ? WHERE id = ?",
                    (hashed_password, session['user_id'])
                )

            conn.commit()
            flash("Profile Updated Successfully!")
            session['user_name'] = new_name.strip()
            # Refresh user dict for template
            user['name'] = new_name.strip()
        except Exception as e:
            flash(f"Error updating profile: {e}")
        finally:
            conn.close()
        return redirect('/profile')

    conn.close()
    return render_template('profile.html', user=user)

# =======================
# HOME
# =======================
@app.route('/')
def home():
    if "user_id" not in session:
        return redirect('/login')
    return render_template('home.html', name=session.get('user_name'))

# =======================
# CROP RECOMMENDATION
# =======================
@app.route('/crop', methods=['GET','POST'])
def crop():
    if "user_id" not in session:
        return redirect('/login')

    predicted_crop = None
    if request.method == "POST":
        try:
            nitrogen = float(request.form['nitrogen'])
            phosphorus = float(request.form['phosphorus'])
            potassium = float(request.form['potassium'])
            temperature = float(request.form['temperature'])
            humidity = float(request.form['humidity'])
            ph = float(request.form['ph'])
            rainfall = float(request.form['rainfall'])

            features = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall]])
            scaled = scaler.transform(features)
            predicted_crop = crop_model.predict(scaled)[0]
        except Exception as e:
            print("Crop Error:", e)

    return render_template('crop.html', crop=predicted_crop)

# =======================
# DISEASE PREDICTION (FIXED)
# =======================
@app.route('/disease', methods=['GET','POST'])
def disease():
    if "user_id" not in session:
        return redirect('/login')

    prediction = None
    confidence = None
    uploaded_image = None
    fertilizer = organic = prevention = pesticide = None

    if request.method == 'POST':
        crop = request.form.get('crop')
        file = request.files.get('image')

        if crop and file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)
            uploaded_image = file.filename

            img = Image.open(filepath).convert('RGB')
            img = img.resize((224,224))
            img_array = np.array(img)/255.0
            img_array = img_array.reshape(1,224,224,3)

            preds = disease_model.predict(img_array)[0]
            allowed_classes = CROP_CLASSES.get(crop, [])
            if not allowed_classes:
                prediction = "Invalid crop selected"
                fertilizer = organic = prevention = pesticide = "N/A"
            else:
                allowed_indices = [disease_classes.index(c) for c in allowed_classes]
                filtered = preds[allowed_indices]
                index = np.argmax(filtered)
                confidence = round(float(filtered[index])*100,2)

                if confidence < 50:
                    prediction = "Uncertain – upload clearer image"
                    fertilizer = organic = prevention = pesticide = "N/A"
                else:
                    prediction = allowed_classes[index]

                    # =========================
                    # ROBUST MAPPING TO SOLUTION
                    # =========================

                    solution_keys = list(DISEASE_SOLUTIONS.keys())

                    matches = get_close_matches(prediction, solution_keys, n=1, cutoff=0.3)
                    solution_key = matches[0] if matches else None

                    if solution_key:
                        solution = DISEASE_SOLUTIONS[solution_key]
                        fertilizer = solution.get("fertilizer","N/A")
                        organic = solution.get("organic","N/A")
                        prevention = solution.get("prevention","N/A")
                        pesticide = solution.get("pesticide","N/A")
                    else:
                        fertilizer = organic = prevention = pesticide = "N/A"

    return render_template(
        'disease.html',
        prediction=prediction,
        confidence=confidence,
        fertilizer=fertilizer,
        organic=organic,
        prevention=prevention,
        pesticide=pesticide,
        uploaded_image=uploaded_image
    )

# =======================
# GOVERNMENT SCHEMES
# =======================
@app.route('/schemes')
def schemes():
    if "user_id" not in session:
        return redirect('/login')
    return render_template('schemes.html')

# =======================
# CHATBOT
# =======================
@app.route('/chatbot', methods=['GET','POST'])
def chatbot():
    if "user_id" not in session:
        return redirect('/login')

    response = "Hello 👋 Ask about crops, diseases, fertilizer or schemes."
    if request.method == 'POST':
        user_input = request.form.get('user_input')
        if user_input:
            response = chatbot_response(user_input)
    return render_template('chatbot.html', response=response)

# =======================
# RUN APP
# =======================
if __name__ == "__main__":
    app.run(debug=True)