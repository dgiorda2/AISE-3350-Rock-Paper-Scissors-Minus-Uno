import cv2
import mediapipe as mp
import os
import urllib.request
import math
import time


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
    num_hands=4,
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

    tip_distance = distance(
        landmarks[tip],
        landmarks[wrist]
    )

    pip_distance = distance(
        landmarks[pip],
        landmarks[wrist]
    )

    return tip_distance > pip_distance * 1.15


def classify_hand(landmarks):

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

    # Rock
    if extended_count == 0:
        return "ROCK"

    # Paper
    if extended_count == 4:
        return "PAPER"

    # Scissors
    if (
        index_extended
        and middle_extended
        and not ring_extended
        and not pinky_extended
    ):
        return "SCISSORS"

    return "UNKNOWN"


# --------------------------------------------------
# Get gesture color
# --------------------------------------------------

def get_color(gesture):

    if gesture == "ROCK":
        return (0, 0, 255)

    elif gesture == "PAPER":
        return (0, 255, 0)

    elif gesture == "SCISSORS":
        return (255, 0, 0)

    else:
        return (255, 255, 255)


# --------------------------------------------------
# Open webcam
# --------------------------------------------------

cap = cv2.VideoCapture(0)

capture_ready = True
capture_start_time = None

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not access camera.")
        break

    # Flip camera horizontally
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape

    # --------------------------------------------------
    # Divide screen into two player areas
    # --------------------------------------------------

    middle_x = width // 2

    cv2.line(
        frame,
        (middle_x, 0),
        (middle_x, height),
        (255, 255, 255),
        2
    )

    # --------------------------------------------------
    # Player labels
    # --------------------------------------------------

    cv2.putText(
        frame,
        "PLAYER 1",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        frame,
        "PLAYER 2",
        (middle_x + 30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # --------------------------------------------------
    # Convert frame for MediaPipe
    # --------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # --------------------------------------------------
    # Detect hands
    # --------------------------------------------------

    results = detector.detect(mp_image)

    player1_hands = []
    player2_hands = []

    # --------------------------------------------------
    # Process detected hands
    # --------------------------------------------------

    for hand_landmarks in results.hand_landmarks:

        gesture = classify_hand(hand_landmarks)

        # Get bounding box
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

        hand_center_x = (x_min + x_max) // 2
        hand_center_y = (y_min + y_max) // 2

        # --------------------------------------------------
        # Determine player
        # --------------------------------------------------

        if hand_center_x < middle_x:

            player = 1

        else:

            player = 2

        # --------------------------------------------------
        # Store hand information
        # --------------------------------------------------

        hand_info = {
            "gesture": gesture,
            "center_y": hand_center_y,
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max
        }

        if player == 1:

            player1_hands.append(hand_info)

        else:

            player2_hands.append(hand_info)

        # --------------------------------------------------
        # Add padding
        # --------------------------------------------------

        padding = 20

        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)

        x_max = min(width, x_max + padding)
        y_max = min(height, y_max + padding)

        # --------------------------------------------------
        # Get color
        # --------------------------------------------------

        barrier_color = get_color(gesture)

        # --------------------------------------------------
        # Draw hand box
        # --------------------------------------------------

        cv2.rectangle(
            frame,
            (x_min, y_min),
            (x_max, y_max),
            barrier_color,
            4
        )

        # --------------------------------------------------
        # Draw gesture
        # --------------------------------------------------

        label_x = x_min
        label_y = y_min - 10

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
    # Sort hands vertically
    #
    # First hand = top
    # Second hand = bottom
    # --------------------------------------------------

    player1_hands.sort(
        key=lambda hand: hand["center_y"]
    )

    player2_hands.sort(
        key=lambda hand: hand["center_y"]
    )

    # --------------------------------------------------
    # Determine if exactly four valid hands exist
    # --------------------------------------------------

    all_hands_valid = (
        len(player1_hands) == 2
        and len(player2_hands) == 2
        and all(
            hand["gesture"] != "UNKNOWN"
            for hand in player1_hands + player2_hands
        )
    )

    # --------------------------------------------------
    # Start two-second countdown
    # --------------------------------------------------

    if all_hands_valid and capture_ready:

        if capture_start_time is None:

            capture_start_time = time.time()

            print()
            print("4 valid hands detected.")
            print("Preparing to capture picture...")

        elapsed_time = time.time() - capture_start_time

        remaining_time = 2 - elapsed_time

        if remaining_time > 0:

            cv2.putText(
                frame,
                f"CAPTURING IN {remaining_time:.1f}",
                (width // 2 - 170, height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3,
                cv2.LINE_AA
            )

        else:

            # --------------------------------------------------
            # Take picture
            # --------------------------------------------------

            captured_frame = frame.copy()

            cv2.imwrite(
                "rps_capture.png",
                captured_frame
            )

            print()
            print("==============================")
            print("PICTURE CAPTURED")
            print("==============================")

            print(
                "PLAYER 1:"
            )

            print(
                f"  Top:    {player1_hands[0]['gesture']}"
            )

            print(
                f"  Bottom: {player1_hands[1]['gesture']}"
            )

            print(
                "PLAYER 2:"
            )

            print(
                f"  Top:    {player2_hands[0]['gesture']}"
            )

            print(
                f"  Bottom: {player2_hands[1]['gesture']}"
            )

            print("==============================")
            print("Saved as rps_capture.png")
            print()

            # --------------------------------------------------
            # Show captured picture
            # --------------------------------------------------

            cv2.imshow(
                "RPS Captured Picture",
                captured_frame
            )

            capture_ready = False

    # --------------------------------------------------
    # Reset capture once the four-hand condition
    # is no longer true
    # --------------------------------------------------

    if not all_hands_valid:

        capture_start_time = None
        capture_ready = True

    # --------------------------------------------------
    # Display current camera
    # --------------------------------------------------

    cv2.imshow(
        "RPS-1 Game",
        frame
    )

    # --------------------------------------------------
    # Quit
    # --------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# --------------------------------------------------
# Clean up
# --------------------------------------------------

cap.release()
detector.close()
cv2.destroyAllWindows()