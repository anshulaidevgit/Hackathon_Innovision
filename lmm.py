import requests
import json

def get_pose_correction(desired_pose, current_pose):
    """
    Sends the desired and detected pose to the LLM and retrieves corrective feedback.
    """
    API_URL = "http://localhost:1234/v1/chat/completions"
    
    # Construct user message with detected vs desired pose
    chatbot_feedback = "Detected pose does not match the desired pose. Adjust the following:\n"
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
        return chatbot_response
    else:
        return f"❌ Error {response.status_code}: {response.text}"

# Example usage:
desired_pose = {
    "Left Knee": 90,
    "Right Knee": 90,
    "Hip 90°": 90,  # One hip should be at 90°
    "Hip 135-180°": (135, 180),  # The other hip should be between 135° and 180°
}

current_pose = {
    "Left Knee": 100,
    "Right Knee": 85,
    "Left Hip": 120,
    "Right Hip": 95,
}

feedback = get_pose_correction(desired_pose, current_pose)
print("\n🔹 LLM Feedback:\n", feedback)
