from flask import Flask, request, jsonify
import numpy as np
import cv2
from flask_cors import CORS
from deepface import DeepFace
import base64

app = Flask(__name__)

# Enable CORS for all routes
CORS(app, resources={r"/*": {"origins": "*"}})

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Helper: Convert base64 to OpenCV image
def base64_to_image(base64_str):
    try:
        image_data = base64.b64decode(base64_str)
        np_arr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print("Error decoding base64:", e)
        return None

# Detect face in image
def detect_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )
    if len(faces) == 0:
        return None
    (x, y, w, h) = faces[0]
    return image[y:y+h, x:x+w]

# Get embedding using DeepFace
def get_embedding(face_image):
    try:
        result = DeepFace.represent(
            img_path=face_image,
            model_name="Facenet",
            enforce_detection=False
        )
        return np.array(result[0]["embedding"])
    except Exception as e:
        print("Error getting embedding:", e)
        return None

# Register face
@app.route('/')
def test():
    return jsonify({"message": "Face registration endpoint is running"}), 200

# Register face
@app.route('/register-face', methods=['POST'])
def register_face():
    try:
        data = request.json.get("image")
        if not data:
            return jsonify({"error": "Image is missing"}), 400

        img = base64_to_image(data)
        if img is None:
            return jsonify({"error": "Invalid image data"}), 400

        face = detect_face(img)
        if face is None:
            return jsonify({"error": "No face detected"}), 400

        embedding = get_embedding(face)
        if embedding is None:
            return jsonify({"error": "Failed to get embedding"}), 500

        return jsonify({"embedding": embedding.tolist()}), 200

    except Exception as e:
        print("Register error:", e)
        return jsonify({"error": str(e)}), 500

# Verify face
@app.route('/verify-face', methods=['POST'])
def verify_face():
    try:
        data = request.json
        image_base64 = data.get("image")
        stored_embedding = data.get("savedEmbedding")

        if not image_base64 or stored_embedding is None:
            return jsonify({"error": "Image or stored embedding missing"}), 400

        img = base64_to_image(image_base64)
        if img is None:
            return jsonify({"error": "Invalid image data"}), 400

        # Get new embedding
        new_embedding = get_embedding(img)
        if new_embedding is None:
            return jsonify({"error": "Failed to get embedding"}), 500

        stored_embedding = np.array(stored_embedding)

        # Cosine similarity
        distance = np.dot(stored_embedding, new_embedding) / (
            np.linalg.norm(stored_embedding) * np.linalg.norm(new_embedding)
        )

        # Threshold (0.35-0.45 for Facenet)
        is_match = distance > 0.35

        return jsonify({
            "match": bool(is_match),
            "distance": float(distance)
        }), 200

    except Exception as e:
        print("Verify error:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # host='0.0.0.0' allows access from other devices
    app.run(debug=True, host='0.0.0.0', port=8080)
