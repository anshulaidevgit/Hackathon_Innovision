from mediapipe import solutions
import numpy as np
import cv2

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
LEFT_HAND_TEXT_COLOR = (0, 255, 0)  # Green for left hand
RIGHT_HAND_TEXT_COLOR = (0, 0, 255)  # Red for right hand
KNOWN_WIDTH_CM = 7  # Approximate width of a human hand in cm

def calculate_distance(landmark1, landmark2, width_in_pixels, known_width_cm=KNOWN_WIDTH_CM):
    pixel_distance = np.linalg.norm(np.array([landmark1.x, landmark1.y]) - np.array([landmark2.x, landmark2.y]))
    distance_cm = (pixel_distance / width_in_pixels) * known_width_cm
    return distance_cm

def calculate_angle(a, b, c):
    """Calculate the angle between three points."""
    a = np.array([a.x, a.y])
    b = np.array([b.x, b.y])
    c = np.array([c.x, c.y])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

def draw_landmarks_on_image(rgb_image, hand_landmarks, handedness, is_left_hand):
    """Draw hand landmarks and display angles/distances on the appropriate side of the screen."""
    annotated_image = np.copy(rgb_image)

    solutions.drawing_utils.draw_landmarks(
        annotated_image,
        hand_landmarks,
        solutions.hands.HAND_CONNECTIONS,
        solutions.drawing_styles.get_default_hand_landmarks_style(),
        solutions.drawing_styles.get_default_hand_connections_style()
    )

    height, width, _ = annotated_image.shape

    # Set text positioning: Left hand on left, Right hand on right
    if is_left_hand:
        text_x = 50  # Place text on the left side
        text_color = LEFT_HAND_TEXT_COLOR
    else:
        text_x = width - 250  # Place text on the right side
        text_color = RIGHT_HAND_TEXT_COLOR

    text_y = MARGIN

    # Handedness Label
    hand_label = "Unknown"
    if handedness:
        if hasattr(handedness[0], "label"):  
            hand_label = handedness[0].label  # Correct property
        elif hasattr(handedness[0], "category_name"):  
            hand_label = handedness[0].category_name  # Fallback

    cv2.putText(annotated_image, hand_label,
                (text_x, text_y), cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, text_color, FONT_THICKNESS, cv2.LINE_AA)

    text_y += 30  # Move text down for further info

    # Get fingertip landmarks
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]

    width_in_pixels = np.linalg.norm(
        np.array([hand_landmarks.landmark[0].x, hand_landmarks.landmark[0].y]) - 
        np.array([hand_landmarks.landmark[5].x, hand_landmarks.landmark[5].y])
    )

    distances = {
        "Thumb-Index": calculate_distance(thumb_tip, index_tip, width_in_pixels),
        "Index-Middle": calculate_distance(index_tip, middle_tip, width_in_pixels),
        "Middle-Ring": calculate_distance(middle_tip, ring_tip, width_in_pixels),
        "Ring-Pinky": calculate_distance(ring_tip, pinky_tip, width_in_pixels),
    }

    for key, value in distances.items():
        print(f"{hand_label} {key} Distance: {value:.2f} cm")
        cv2.putText(annotated_image, f"{key}: {value:.2f} cm", 
                    (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, text_color, 2, cv2.LINE_AA)
        text_y += 30  # Move text down for the next item

    # Calculate angles for major finger joints
    angles = {
        "Thumb CMC": calculate_angle(hand_landmarks.landmark[2], hand_landmarks.landmark[3], hand_landmarks.landmark[4]),
        "Index PIP": calculate_angle(hand_landmarks.landmark[5], hand_landmarks.landmark[6], hand_landmarks.landmark[8]),
        "Middle PIP": calculate_angle(hand_landmarks.landmark[9], hand_landmarks.landmark[10], hand_landmarks.landmark[12]),
        "Ring PIP": calculate_angle(hand_landmarks.landmark[13], hand_landmarks.landmark[14], hand_landmarks.landmark[16]),
        "Pinky PIP": calculate_angle(hand_landmarks.landmark[17], hand_landmarks.landmark[18], hand_landmarks.landmark[20]),
    }

    for key, value in angles.items():
        print(f"{hand_label} {key} Angle: {value:.2f} degrees")
        cv2.putText(annotated_image, f"{key}: {value:.2f}°", 
                    (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.6, text_color, 2, cv2.LINE_AA)
        text_y += 30  # Move text down

    return annotated_image

cap = cv2.VideoCapture(0)

with solutions.hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)  # Flip the camera horizontally
        results = hands.process(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                handedness = results.multi_handedness[idx].classification  # Get hand type (Left/Right)
                is_left_hand = "Left" in handedness[0].label if hasattr(handedness[0], "label") else False
                image = draw_landmarks_on_image(image, hand_landmarks, handedness, is_left_hand)

        cv2.imshow("Hand Tracking", image)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
