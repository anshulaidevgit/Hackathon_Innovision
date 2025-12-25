import cv2
import mediapipe as mp
import numpy as np
import requests
import json

# Load the image
image_path = "pose3.jpg"  # Change this to the correct image file path
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Function to calculate joint angles
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360 - angle

    return angle

# Process image with Pose Model
with mp_pose.Pose(static_image_mode=True, model_complexity=2) as pose:
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        
        # Extract keypoints
        keypoints = {
            "left_shoulder": mp_pose.PoseLandmark.LEFT_SHOULDER,
            "left_elbow": mp_pose.PoseLandmark.LEFT_ELBOW,
            "left_wrist": mp_pose.PoseLandmark.LEFT_WRIST,
            "right_shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
            "right_elbow": mp_pose.PoseLandmark.RIGHT_ELBOW,
            "right_wrist": mp_pose.PoseLandmark.RIGHT_WRIST,
            "left_hip": mp_pose.PoseLandmark.LEFT_HIP,
            "left_knee": mp_pose.PoseLandmark.LEFT_KNEE,
            "right_hip": mp_pose.PoseLandmark.RIGHT_HIP,
            "right_knee": mp_pose.PoseLandmark.RIGHT_KNEE,
        }

        coords = {name: [landmarks[val.value].x, landmarks[val.value].y] for name, val in keypoints.items()}

        # Calculate joint angles
        angles = {
            "Left Elbow": calculate_angle(coords["left_shoulder"], coords["left_elbow"], coords["left_wrist"]),
            "Right Elbow": calculate_angle(coords["right_shoulder"], coords["right_elbow"], coords["right_wrist"]),
            "Left Shoulder": calculate_angle(coords["right_shoulder"], coords["left_shoulder"], coords["left_elbow"]),
            "Right Shoulder": calculate_angle(coords["right_elbow"], coords["right_shoulder"], coords["left_shoulder"]),
            "Left Hip": calculate_angle(coords["left_shoulder"], coords["left_hip"], coords["left_knee"]),
            "Right Hip": calculate_angle(coords["right_shoulder"], coords["right_hip"], coords["right_knee"]),
        }

        # Print detected angles
        for name, angle in angles.items():
            print(f"{name} Angle: {angle:.2f}°")

        # Define the **desired** push-up pose conditions
        desired_pose = {
            "Hip": 180,
            "Elbow": 90,
            "Wide Push-up Shoulder": 90,
            "Close Grip Push-up Shoulder": (0, 45)  # Below 45°
        }

        # Check if the detected pose meets criteria
        is_wide_pushup = angles["Left Shoulder"] == 90 and angles["Right Shoulder"] == 90
        is_close_grip_pushup = (0 <= angles["Left Shoulder"] <= 45) and (0 <= angles["Right Shoulder"] <= 45)

        corrections_needed = []

        # Ignore minor errors (differences under 15°)
        def check_and_add(name, detected, target):
            if abs(detected - target) > 15:
                difference = target - detected
                corrections_needed.append(f"- {name}: Adjust by {int(difference)}°")

        check_and_add("Left Hip", angles["Left Hip"], 180)
        check_and_add("Right Hip", angles["Right Hip"], 180)
        check_and_add("Left Elbow", angles["Left Elbow"], 90)
        check_and_add("Right Elbow", angles["Right Elbow"], 90)

        chatbot_feedback = ""

        if not corrections_needed:
            chatbot_feedback = "You're doing great! Your form is very close to perfect. Keep it up! 💪"
        else:
            chatbot_feedback = "To correct the push-up position:\n" + "\n".join(corrections_needed)

        if is_wide_pushup:
            chatbot_feedback += "\n✅ The person is doing a **Wide Push-up** correctly!"
        elif is_close_grip_pushup:
            chatbot_feedback += "\n✅ The person is doing a **Close Grip Push-up** correctly!"
        else:
            chatbot_feedback += "\n- Shoulder angle does not match **Wide or Close Grip Push-up** criteria."

        # Send feedback to LM Studio API with STRICT PROMPT
        API_URL = "http://localhost:1234/v1/chat/completions"
        messages = [
    {
        "role": "system",
        "content": (
            "You are a **highly experienced physiotherapist** with 10+ years of expertise in biomechanics. "
            "Your responses must be **short, direct, and actionable**—as if guiding a patient in real-time. "
            "Avoid over-explaining or summarizing. Skip small corrections (±5°). "
            "Focus on **major adjustments** only and acknowledge correct form when applicable."
        )
    },
    {
        "role": "user",
        "content": chatbot_feedback  # Pass the detected pose feedback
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
            print("\n🔹 LM Studio Response:\n")
            print(chatbot_response)
        else:
            print(f"❌ Error {response.status_code}: {response.text}")

        # Track used text positions to avoid collisions
        used_positions = []

        # Draw angles at correct locations
        for (name, angle), (point, color) in zip(angles.items(), [
            (coords["left_elbow"], (0, 255, 0)),
            (coords["right_elbow"], (0, 255, 0)),
            (coords["left_shoulder"], (255, 0, 0)),
            (coords["right_shoulder"], (255, 0, 0)),
            (coords["left_hip"], (0, 0, 255)),
            (coords["right_hip"], (0, 0, 255)),
        ]):
            position = np.multiply(point, [image.shape[1], image.shape[0]]).astype(int)

            # Avoid collisions
            shift_y = 0
            for used_pos in used_positions:
                if abs(used_pos[0] - position[0]) < 20 and abs(used_pos[1] - position[1]) < 20:
                    shift_y += 15  # Move text down if it collides

            position = (position[0], position[1] + shift_y)
            used_positions.append(position)

            # Draw text
            cv2.putText(image, f"{int(angle)}°", position, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        # Draw pose landmarks
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

# Display the processed image
cv2.imshow("Pose Estimation", image)
cv2.waitKey(0)
cv2.destroyAllWindows()