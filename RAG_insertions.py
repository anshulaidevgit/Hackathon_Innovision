import pyodbc
import json
from sentence_transformers import SentenceTransformer

# ✅ Load Embedding Model
model = SentenceTransformer("all-MiniLM-L6-v2")  # You can replace with another model

# ✅ SQL Server Connection Details
server = "DESKTOP-S0M48FL\\SQLEXPRESS"  # Ensure double backslashes
database = "innovision"
username = "****"
password = "****"
use_windows_auth = False  # Change to True for Windows Authentication

# ✅ Establish Connection
if use_windows_auth:
    conn = pyodbc.connect(
        f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};Trusted_Connection=yes;"
    )
else:
    conn = pyodbc.connect(
        f"DRIVER={{SQL Server}};SERVER={server};DATABASE={database};UID={username};PWD={password}"
    )

cursor = conn.cursor()

# ✅ 10 Sample Documents for RAG Table
documents = [
    
    {
        "exercise_label": "Bridging Exercise",
        "text": "Bridging is a strength and stability exercise that primarily targets the gluteal muscles, hamstrings, lower back, and core. It involves lying on the back with knees bent and feet flat on the ground, then lifting the hips off the floor while keeping the shoulders and feet planted. The movement strengthens the posterior chain, enhances spinal stability, and improves hip mobility. This exercise is beneficial for rehabilitation, posture correction, and injury prevention, particularly for the lower back and hips. Variations include single-leg bridges, resistance band bridges, and weighted bridges to increase difficulty.",
        "description": "Bridging is a strength and stability exercise that primarily targets the gluteal muscles, hamstrings, lower back, and core. It involves lying on the back with knees bent and feet flat on the ground, then lifting the hips off the floor while keeping the shoulders and feet planted. The movement strengthens the posterior chain, enhances spinal stability, and improves hip mobility. This exercise is beneficial for rehabilitation, posture correction, and injury prevention, particularly for the lower back and hips. Variations include single-leg bridges, resistance band bridges, and weighted bridges to increase difficulty.",
        "constraints": {
            "left_hip": 165.0,
            "right_hip": 165.0,
            "left_knee": [40, 90],
            "right_knee": [40, 90]
        }
    },
    {
        "exercise_label": "Donkey Kick",
        "text": "A lower-body exercise that targets the glutes, hamstrings, and core. It involves getting on all fours (quadruped position) and extending one leg upward while keeping the knee bent at 90°. This movement strengthens the gluteus maximus, improves hip mobility, and enhances lower back stability. Variations include resistance band donkey kicks and straight-leg extensions for added intensity.",
        "description": "A lower-body exercise that targets the glutes, hamstrings, and core. It involves getting on all fours (quadruped position) and extending one leg upward while keeping the knee bent at 90°. This movement strengthens the gluteus maximus, improves hip mobility, and enhances lower back stability. Variations include resistance band donkey kicks and straight-leg extensions for added intensity.",
        "constraints": {
            "left_hip": 90.0,
            "right_hip": [160, 170],
            "left_knee": 90.0,
            "right_knee": 90.0,
            "left_shoulder": 90.0,
            "right_shoulder": 90.0,
            "left_elbow": 180.0,
            "right_elbow": 180.0
        }
    },
    {
        "exercise_label": "Seated Hamstring Stretch",
        "text": "The Seated Hamstring Stretch is a flexibility exercise designed to lengthen and release tension in the hamstrings, lower back, and calves. It involves sitting on the floor with both legs fully extended forward and slowly reaching towards the toes while maintaining a neutral spine.",
        "description": "The Seated Hamstring Stretch is a flexibility exercise designed to lengthen and release tension in the hamstrings, lower back, and calves. It involves sitting on the floor with both legs fully extended forward and slowly reaching towards the toes while maintaining a neutral spine.",
        "constraints": {
            "left_hip": 90.0,
            "right_hip": 90.0,
            "left_knee": 180.0,
            "right_knee": 180.0,
            "left_elbow": 160.0,
            "right_elbow": 160.0,
            "left_shoulder": 160.0,
            "right_shoulder": 160.0
        }
    },
    {
        "exercise_label": "Lunges",
        "text": "Lunges are a compound lower-body exercise that primarily targets the quadriceps, hamstrings, glutes, and calves, while also engaging the core for stability. The exercise involves stepping forward (or backward) with one leg, lowering the hips until both knees form approximately 90-degree angles, and then returning to the starting position.",
        "description": "Lunges are a compound lower-body exercise that primarily targets the quadriceps, hamstrings, glutes, and calves, while also engaging the core for stability. The exercise involves stepping forward (or backward) with one leg, lowering the hips until both knees form approximately 90-degree angles, and then returning to the starting position.",
        "constraints": {
            "left_hip": [85, 105],
            "right_hip": [120, 180],
            "left_knee": [85, 95],
            "right_knee": [90, 175],
            "left_elbow": [90, 180],
            "right_elbow": [90, 180],
            "left_shoulder": [90, 180],
            "right_shoulder": [90, 180]
        }
    },
    {
        "exercise_label": "Push-Ups",
        "text": "Push-ups are a fundamental bodyweight exercise that primarily target the chest (pectoralis major), shoulders (deltoids), triceps, and core muscles. They involve lowering and raising the body using arm strength while maintaining a rigid plank-like posture.",
        "description": "Push-ups are a fundamental bodyweight exercise that primarily target the chest (pectoralis major), shoulders (deltoids), triceps, and core muscles. They involve lowering and raising the body using arm strength while maintaining a rigid plank-like posture.",
        "constraints": {
            "left_hip": 175.0,
            "right_hip": 175.0,
            "left_elbow": 90.0,
            "right_elbow": 90.0,
            "left_shoulder": 135.0,
            "right_shoulder": 135.0,
            "left_knee": 180.0,
            "right_knee": 180.0
        }
    },
    {
        "exercise_label": "Quad Stretch",
        "text": "The Quadriceps Stretch is a flexibility exercise that targets the quadriceps muscles in the front of the thigh. It is performed by standing on one leg while pulling the opposite foot towards the glutes, keeping the knees close together and maintaining an upright posture.",
        "description": "The Quadriceps Stretch is a flexibility exercise that targets the quadriceps muscles in the front of the thigh. It is performed by standing on one leg while pulling the opposite foot towards the glutes, keeping the knees close together and maintaining an upright posture.",
        "constraints": {
            "left_knee": 130.0,
            "right_knee": 180.0,
            "left_hip": 180.0,
            "right_hip": 180.0,
            "left_shoulder": 180.0,
            "right_shoulder": 180.0,
            "left_elbow": 90.0,
            "right_elbow": 180.0
        }
    },
    {
        "exercise_label": "Single Leg Balance",
        "text": "The Single Leg Balance exercise is a foundational movement designed to improve balance, proprioception, and lower-body strength.",
        "description": "The Single Leg Balance exercise is a foundational movement designed to improve balance, proprioception, and lower-body strength.",
        "constraints": {
            "left_elbow": 170.85,
            "right_elbow": 166.02,
            "left_shoulder": 110.57,
            "right_shoulder": 121.49,
            "left_hip": 174.12,
            "right_hip": 175.79,
            "left_knee": 179.07,
            "right_knee": 177.86
        }
    },
    {
        "exercise_label": "Thoracic Rotation in Quadruped",
        "text": "Thoracic Rotation is a fundamental mobility exercise designed to improve rotational movement in the thoracic spine.",
        "description": "Thoracic Rotation is a fundamental mobility exercise designed to improve rotational movement in the thoracic spine.",
        "constraints": {
            "left_elbow": 135.5,
            "right_elbow": 140.2,
            "left_shoulder": 95.8,
            "right_shoulder": 105.6,
            "left_hip": 90.0,
            "right_hip": 92.3,
            "left_knee": 100.7,
            "right_knee": 98.9
        }
    }


]

# ✅ Function to Generate Embeddings
def get_embedding(text):
    embedding = model.encode(text, normalize_embeddings=True)  # Normalize for better similarity search
    return json.dumps(embedding.tolist())  # Convert to JSON for SQL storage

# ✅ Insert Data with Embeddings into `RAG` Table
for doc in documents:
    embedding_json = get_embedding(doc["text"])  # Generate Embedding

    cursor.execute(
    "INSERT INTO RAG (text, description, exercise_label, constraints, embedding) VALUES (?, ?, ?, ?, ?)",
    (doc["text"], doc["description"], doc["exercise_label"], json.dumps(doc["constraints"]), embedding_json)
    )


conn.commit()
print("✅ 10 Documents Stored Successfully in `RAG` Table!")

# ✅ Fetch and Display Stored Records for Verification
cursor.execute("SELECT id, text, description, exercise_label, constraints FROM RAG")
rows = cursor.fetchall()

print("\n✅ Stored Records:")
for row in rows:
    print(f"ID: {row[0]}\nText: {row[1]}\nDescription: {row[2]}\nLabel: {row[3]}\nConstraints: {row[4]}\n{'-'*50}")

cursor.close()
conn.close()
