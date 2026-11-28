import cv2
import mediapipe as mp
import os
import urllib.request
import math

# --------------------------------------------------
# Download MediaPipe hand model if it doesn't exist
# --------------------------------------------------

MODEL_PATH = "hand_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand tracking model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Hand tracking model downloaded.")


# --------------------------------------------------
# Set up MediaPipe Hand Landmarker
# --------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = HandLandmarker.create_from_options(options)


# --------------------------------------------------
# Finger detection
# --------------------------------------------------

def distance(point1, point2):
    return math.sqrt(
        (point1.x - point2.x) ** 2 +
        (point1.y - point2.y) ** 2
    )


def finger_is_extended(landmarks, tip, pip, mcp, wrist):
    """
    Determines whether a finger is extended by comparing
    the distance from the fingertip to the wrist against
    the PIP joint to the wrist.
    """

    tip_distance = distance(landmarks[tip], landmarks[wrist])
    pip_distance = distance(landmarks[pip], landmarks[wrist])

    return tip_distance > pip_distance * 1.15


def classify_hand(landmarks):

    # MediaPipe landmark indices:
    #
    # Index:
    # Tip = 8
    # PIP = 6
    # MCP = 5
    #
    # Middle:
    # Tip = 12
    # PIP = 10
    # MCP = 9
    #
    # Ring:
    # Tip = 16
    # PIP = 14
    # MCP = 13
    #
    # Pinky:
    # Tip = 20
    # PIP = 18
    # MCP = 17
    #
    # Wrist = 0

    wrist = 0

    index_extended = finger_is_extended(
        landmarks, 8, 6, 5, wrist
    )

    middle_extended = finger_is_extended(
        landmarks, 12, 10, 9, wrist
    )

    ring_extended = finger_is_extended(
        landmarks, 16, 14, 13, wrist
    )

    pinky_extended = finger_is_extended(
        landmarks, 20, 18, 17, wrist
    )

    fingers = [
        index_extended,
        middle_extended,
        ring_extended,
        pinky_extended
    ]

    extended_count = sum(fingers)

    # ----------------------------------------------
    # Rock
    # ----------------------------------------------

    if extended_count == 0:
        return "ROCK"

    # ----------------------------------------------
    # Paper
    # ----------------------------------------------

    if extended_count == 4:
        return "PAPER"

    # ----------------------------------------------
    # Scissors
    # ----------------------------------------------

    if (
        index_extended
        and middle_extended
        and not ring_extended
        and not pinky_extended
    ):
        return "SCISSORS"

    # ----------------------------------------------
    # Anything else
    # ----------------------------------------------

    return "UNKNOWN"


# --------------------------------------------------
# Open webcam
# --------------------------------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not access camera.")
        break

    # Flip camera horizontally
    frame = cv2.flip(frame, 1)

    # Get frame dimensions
    height, width, _ = frame.shape

    # Convert OpenCV image to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect hands
    results = detector.detect(mp_image)

    # --------------------------------------------------
    # Process each detected hand
    # --------------------------------------------------

    for hand_landmarks in results.hand_landmarks:

        # ----------------------------------------------
        # Classify hand
        # ----------------------------------------------

        gesture = classify_hand(hand_landmarks)

        # ----------------------------------------------
        # Find bounding box
        # ----------------------------------------------

        x_coordinates = [
            int(landmark.x * width)
            for landmark in hand_landmarks
        ]

        y_coordinates = [
            int(landmark.y * height)
            for landmark in hand_landmarks
        ]

        x_min = min(x_coordinates)
        x_max = max(x_coordinates)
        y_min = min(y_coordinates)
        y_max = max(y_coordinates)

        # Add padding around hand
        padding = 20

        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(width, x_max + padding)
        y_max = min(height, y_max + padding)

        # ----------------------------------------------
        # Choose barrier color
        # ----------------------------------------------

        if gesture == "ROCK":
            barrier_color = (0, 0, 255)

        elif gesture == "PAPER":
            barrier_color = (0, 255, 0)

        elif gesture == "SCISSORS":
            barrier_color = (255, 0, 0)

        else:
            barrier_color = (255, 255, 255)

        # ----------------------------------------------
        # Draw barrier
        # ----------------------------------------------

        cv2.rectangle(
            frame,
            (x_min, y_min),
            (x_max, y_max),
            barrier_color,
            4
        )

        # ----------------------------------------------
        # Draw label
        # ----------------------------------------------

        label_x = x_min
        label_y = y_min - 10

        # If label would go off the top of the screen,
        # put it below the box instead
        if label_y < 25:
            label_y = y_max + 25

        cv2.putText(
            frame,
            gesture,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            barrier_color,
            2,
            cv2.LINE_AA
        )

    # --------------------------------------------------
    # Display camera
    # --------------------------------------------------

    cv2.imshow("RPS-1 Hand Recognition", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# --------------------------------------------------
# Clean up
# --------------------------------------------------

cap.release()
detector.close()
cv2.destroyAllWindows()
