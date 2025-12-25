import cv2
import mediapipe as mp
import requests
import json
import threading

# ✅ LLM API URL (Ensure LM Studio is running and serving API)
API_URL = "http://localhost:1234/v1/chat/completions"

# ✅ Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

# ✅ Open the webcam
cap = cv2.VideoCapture(0)

latest_landmarks = None  # Store latest detected pose
processing = False  # Flag to track if LLM is processing
lock = threading.Lock()  # Thread lock to manage access

# ✅ Correctly Map MediaPipe Landmark Names
LANDMARK_NAMES = {
    mp_pose.PoseLandmark.NOSE: "Nose",
    mp_pose.PoseLandmark.LEFT_EYE_INNER: "Left Eye Inner",
    mp_pose.PoseLandmark.LEFT_EYE: "Left Eye",
    mp_pose.PoseLandmark.LEFT_EYE_OUTER: "Left Eye Outer",
    mp_pose.PoseLandmark.RIGHT_EYE_INNER: "Right Eye Inner",
    mp_pose.PoseLandmark.RIGHT_EYE: "Right Eye",
    mp_pose.PoseLandmark.RIGHT_EYE_OUTER: "Right Eye Outer",
    mp_pose.PoseLandmark.LEFT_EAR: "Left Ear",
    mp_pose.PoseLandmark.RIGHT_EAR: "Right Ear",
    mp_pose.PoseLandmark.MOUTH_LEFT: "Mouth Left",
    mp_pose.PoseLandmark.MOUTH_RIGHT: "Mouth Right",
    mp_pose.PoseLandmark.LEFT_SHOULDER: "Left Shoulder",
    mp_pose.PoseLandmark.RIGHT_SHOULDER: "Right Shoulder",
    mp_pose.PoseLandmark.LEFT_ELBOW: "Left Elbow",
    mp_pose.PoseLandmark.RIGHT_ELBOW: "Right Elbow",
    mp_pose.PoseLandmark.LEFT_WRIST: "Left Wrist",
    mp_pose.PoseLandmark.RIGHT_WRIST: "Right Wrist",
    mp_pose.PoseLandmark.LEFT_PINKY: "Left Pinky",
    mp_pose.PoseLandmark.RIGHT_PINKY: "Right Pinky",
    mp_pose.PoseLandmark.LEFT_INDEX: "Left Index",
    mp_pose.PoseLandmark.RIGHT_INDEX: "Right Index",
    mp_pose.PoseLandmark.LEFT_THUMB: "Left Thumb",
    mp_pose.PoseLandmark.RIGHT_THUMB: "Right Thumb",
    mp_pose.PoseLandmark.LEFT_HIP: "Left Hip",
    mp_pose.PoseLandmark.RIGHT_HIP: "Right Hip",
    mp_pose.PoseLandmark.LEFT_KNEE: "Left Knee",
    mp_pose.PoseLandmark.RIGHT_KNEE: "Right Knee",
    mp_pose.PoseLandmark.LEFT_ANKLE: "Left Ankle",
    mp_pose.PoseLandmark.RIGHT_ANKLE: "Right Ankle",
    mp_pose.PoseLandmark.LEFT_HEEL: "Left Heel",
    mp_pose.PoseLandmark.RIGHT_HEEL: "Right Heel",
    mp_pose.PoseLandmark.LEFT_FOOT_INDEX: "Left Foot Index",
    mp_pose.PoseLandmark.RIGHT_FOOT_INDEX: "Right Foot Index",
}

def send_to_llm(landmarks_dict):
    """Send pose landmarks to LLM and print the response."""
    global processing

    # Convert landmarks dictionary to JSON format
    landmarks_text = json.dumps(landmarks_dict, indent=2)

    # Define messages for LLM
    messages = [
        {"role": "system", "content": "You are an AI that analyzes human body poses."},
        {"role": "user", "content": f"Summarize the human pose based on these body landmarks:\n{landmarks_text}"}
    ]

    payload = {
        "model": "your_model_name_here",  # Change to your loaded model name
        "messages": messages,
        "temperature": 0.5,
        "max_tokens": 300
    }

    try:
        response = requests.post(API_URL, headers={"Content-Type": "application/json"}, data=json.dumps(payload))
        if response.status_code == 200:
            result = response.json()
            print("\n[LLM RESPONSE]:\n", result["choices"][0]["message"]["content"])
        else:
            print(f"❌ LLM Error {response.status_code}: {response.text}")
    except Exception as e:
        print(f"❌ LLM Connection Failed: {e}")

    # LLM has finished processing, allow the next frame to be sent
    processing = False  

def llm_worker():
    """Continuously check for the latest frame and process it when LLM is ready."""
    global latest_landmarks, processing

    while True:
        if latest_landmarks and not processing:
            with lock:
                processing = True  # Prevent multiple requests at once
                landmarks_dict = latest_landmarks.copy()  # Copy latest frame

            print("\n[INFO] Sending latest frame to LLM for analysis...")
            send_to_llm(landmarks_dict)  # Send to LLM

# ✅ Start LLM processing in a separate thread
threading.Thread(target=llm_worker, daemon=True).start()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process frame with MediaPipe Pose
    results = pose.process(rgb_frame)

    if results.pose_landmarks:
        # Draw landmarks on the frame
        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
        )

        # Extract landmarks and store for LLM processing
        landmarks_dict = {
            LANDMARK_NAMES[landmark]: {
                "x": round(results.pose_landmarks.landmark[landmark].x, 4),
                "y": round(results.pose_landmarks.landmark[landmark].y, 4)
            }
            for landmark in LANDMARK_NAMES.keys() if results.pose_landmarks.landmark[landmark].visibility > 0.5
        }

        with lock:
            latest_landmarks = landmarks_dict  # Update the latest landmarks

    # Display the frame
    cv2.imshow("Full Body Landmark Detection", frame)

    # Exit if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
