from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import json
import pyodbc
from sentence_transformers import SentenceTransformer

app = Flask(__name__)

# Apply CORS globally with appropriate settings
CORS(app, resources={r"/*": {"origins": "*"}})

# ✅ Load the Embedding Model
model = SentenceTransformer("all-MiniLM-L6-v2")

# ✅ SQL Server Connection Details
server = "DESKTOP-S0M48FL\\SQLEXPRESS"
database = "innovision"
username = "***"
password = "****"
use_windows_auth = False

# ✅ Establish Connection
def get_db_connection():
    if use_windows_auth:
        return pyodbc.connect(
            f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};Trusted_Connection=yes;"
        )
    else:
        return pyodbc.connect(
            f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};UID={username};PWD={password}"
        )

@app.route("/search", methods=["POST"])
def search():
    try:
        data = request.json
        query_text = data.get("query_text", "").strip()
        
        if not query_text:
            return jsonify({"error": "Query text is required"}), 400

        # ✅ Generate Query Embedding
        query_embedding = model.encode(query_text, normalize_embeddings=True).tolist()

        # ✅ Query SQL Server for Top 3 Most Similar Documents from `RAG`
        sql_query = """
        SELECT TOP 3 
            id, text, description, exercise_label, constraints, 
            dbo.CosineSimilarity(embedding, ?) AS similarity
        FROM RAG
        ORDER BY similarity DESC;
        """

        # ✅ Execute Query
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql_query, (json.dumps(query_embedding),))  # Ensure correct format
            results = cursor.fetchall()
        
        # ✅ Prepare Response as a Dictionary
        response = {}
        for row in results:
            response[row[3]] = {  # Using exercise_label as the key
                "id": row[0],
                "text": row[1],
                "description": row[2],
                "constraints": row[4],
                "similarity": round(row[5], 4)
            }

        # ✅ Store response in global variable for /exercise endpoint
        global exercise_response
        exercise_response = response

        return jsonify({"message": "Search completed successfully. Retrieve results from /exercise"})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/exercises", methods=["GET"])
def exercise():
    try:
        if not exercise_response:
            return jsonify({"error": "No data available. Perform a search first."}), 400
        return jsonify(exercise_response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    exercise_response = {}  # Initialize empty global variable
    app.run(host="0.0.0.0", port=5000, debug=True)