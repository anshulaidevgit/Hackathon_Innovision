from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import json
import pyodbc
from sentence_transformers import SentenceTransformer

app = Flask(__name__)

# Apply CORS globally with appropriate settings
CORS(app, resources={r"/*": {"origins": "*"}})

# Additional header handling for all responses
@app.after_request
def add_cors_headers(response):
    response.headers.add('Access-Control-Allow-Origin', 'http://localhost:3000')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    response.headers.add('Access-Control-Allow-Credentials', 'true')
    return response

# Load the Embedding Model
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# SQL Server Connection Details
server = "DESKTOP-S0M48FL\\SQLEXPRESS"
database = "innovision"
username = "****"
password = "****"
use_windows_auth = False

# Establish Connection to Database
def get_db_connection():
    if use_windows_auth:
        return pyodbc.connect(
            f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};Trusted_Connection=yes;"
        )
    else:
        return pyodbc.connect(
            f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};UID={username};PWD={password}"
        )

# Function to get pose correction from LLM
def get_pose_correction(pose_name, desired_pose, current_pose):
    """
    Sends the desired and detected pose along with the pose name to the LLM for corrective feedback.
    """
    API_URL = "http://localhost:1234/v1/chat/completions"

    # Construct user message with detected vs desired pose
    chatbot_feedback = f"Pose Name: {pose_name}\nDetected pose does not match the desired pose. Adjust the following:\n"

    for key, desired_value in desired_pose.items():
        if key in current_pose:
            actual_value = current_pose[key]
            if isinstance(desired_value, tuple):  # If a range is defined
                if not (desired_value[0] <= actual_value <= desired_value[1]):
                    chatbot_feedback += f"- {key} should be between {desired_value[0]}° and {desired_value[1]}° (Currently: {int(actual_value)}°)\n"
            else:  # If exact value is needed
                if actual_value != desired_value:
                    chatbot_feedback += f"- {key} should be at {desired_value}° (Currently: {int(actual_value)}°)\n"

    messages = [
        {
            "role": "system",
            "content": (
                "You are an experienced physiotherapist with over 10 years of practice in human biomechanics and rehabilitation. "
                "Your responses should be precise, direct, and to the point. Provide corrective feedback as if guiding a patient in real-time. "
                "Focus on actionable adjustments based on the detected angles. Do not add unnecessary explanations—just tell the user what to adjust."
            )
        },
        {
            "role": "user",
            "content": chatbot_feedback  # Pass the detected pose feedback along with the pose name
        }
    ]

    payload = {
        "model": "your_model_name_here",  # Replace with your model name (e.g., "mistral-7b")
        "messages": messages,
        "temperature": 0,
        "max_tokens": 500
    }

    response = requests.post(API_URL, headers={"Content-Type": "application/json"}, data=json.dumps(payload))

    if response.status_code == 200:
        result = response.json()
        chatbot_response = result["choices"][0]["message"]["content"]
        return chatbot_response
    else:
        return f"❌ Error {response.status_code}: {response.text}"

# API Endpoint for Pose Correction
@app.route("/get_pose_correction", methods=["POST"])
def pose_correction_endpoint():
    data = request.json
    pose_name = data.get("pose_name", "Unknown Pose")
    desired_pose = data.get("desired_pose", {})
    current_pose = data.get("current_pose", {})
    feedback = get_pose_correction(pose_name, desired_pose, current_pose)
    return jsonify({"pose_name": pose_name, "feedback": feedback})

# API Endpoint for Semantic Search
@app.route("/search", methods=["POST", "OPTIONS"])
def search():
    # Handle preflight OPTIONS request
    if request.method == "OPTIONS":
        response = jsonify({"status": "ok"})
        return response

    try:
        data = request.json
        query_text = data.get("query_text", "").strip()

        if not query_text:
            return jsonify({"error": "Query text is required"}), 400

        # Generate Query Embedding
        query_embedding = embedding_model.encode(query_text, normalize_embeddings=True).tolist()

        # Query SQL Server for Top 3 Most Similar Documents from `RAG`
        sql_query = """
        SELECT TOP 3 
            id, text, description, exercise_label, constraints, 
            dbo.CosineSimilarity(embedding, ?) AS similarity
        FROM RAG
        ORDER BY similarity DESC;
        """

        # Execute Query
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql_query, (json.dumps(query_embedding),))
            results = cursor.fetchall()

        # Prepare Response as a Dictionary
        response = {}
        for row in results:
            response[row[3]] = {
                "id": row[0],
                "text": row[1],
                "description": row[2],
                "constraints": row[4],
                "similarity": round(row[5], 4)
            }

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run the Flask App
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)