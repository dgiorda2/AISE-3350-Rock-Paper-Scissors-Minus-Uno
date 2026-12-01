import cv2
import mediapipe as mp
import os
import urllib.request
import math
import time

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ret, frame = cap.read()

cv2.imshow("Camera", frame)


# MediaPipe setup

MODEL_PATH = "hand_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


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

hand = HandLandmarker.create_from_options(options)


# Functions To Detect Hand Gestures

def scissorsDetection(landmarks):

    if landmarks[8].y < landmarks[6].y:

        if landmarks[12].y < landmarks[10].y:

            if landmarks[16].y > landmarks[14].y:

                if landmarks[20].y > landmarks[18].y:

                    return True

    return False


def paperDetection(landmarks):

    if landmarks[8].y < landmarks[6].y:

        if landmarks[12].y < landmarks[10].y:

            if landmarks[16].y < landmarks[14].y:

                if landmarks[20].y < landmarks[18].y:

                    return True

    return False


def rockDetection(landmarks):

    if landmarks[8].y > landmarks[5].y:

        if landmarks[12].y > landmarks[9].y:

            if landmarks[16].y > landmarks[13].y:

                if landmarks[20].y > landmarks[17].y:

                    return True

    return False


capture_ready = True
capture_start_time = None


while True:

    success, frame = cap.read()

    if success:

        gestures = []

        height, width, _ = frame.shape

        RGB_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,data=RGB_frame)

        result = hand.detect(mp_image)

        if result.hand_landmarks:

            for hand_landmarks in result.hand_landmarks:

                x_box_coords = []
                y_box_coords = []

                for landmark in hand_landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    x_box_coords.append(x)
                    y_box_coords.append(y)

                    # Landmark circles removed for performance
                    # cv2.circle(
                    #     frame,
                    #     (x, y),
                    #     5,
                    #     (0, 255, 0),
                    #     -1
                    # )

                min_x = min(x_box_coords)
                max_x = max(x_box_coords)
                min_y = min(y_box_coords)
                max_y = max(y_box_coords)

                box_color = (255, 255, 255)

                Text = "No Gesture/Unknown Gesture"

                if(scissorsDetection(hand_landmarks)):

                    box_color = (255, 0, 0)
                    Text = "Scissors"

                elif(paperDetection(hand_landmarks)):

                    box_color = (0, 255, 0)
                    Text = "Paper"

                elif(rockDetection(hand_landmarks)):

                    box_color = (0, 0, 255)
                    Text = "Rock"

                gestures.append(Text)

                cv2.rectangle(
                    frame,
                    (min_x, min_y),
                    (max_x, max_y),
                    box_color,
                    2
                )

                cv2.putText(
                    frame,
                    Text,
                    (min_x, min_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    box_color,
                    2
                )


        cv2.line(frame,(width // 2, 0),(width // 2, height),(0, 0, 0),10)

        cv2.putText(frame,"Player One",(width // 6, 50),cv2.FONT_HERSHEY_SIMPLEX,1.5,(255, 255, 255),2)

        cv2.putText(frame,"Player Two",(int(width * 0.67), 50),cv2.FONT_HERSHEY_SIMPLEX,1.5,(255, 255, 255),2)


        # Picture capture

        all_hands_valid = (len(gestures) == 4 and gestures[0] != "No Gesture/Unknown Gesture" and gestures[1] != "No Gesture/Unknown Gesture" and gestures[2] != "No Gesture/Unknown Gesture" and gestures[3] != "No Gesture/Unknown Gesture")


        if all_hands_valid and capture_ready:

            if capture_start_time is None:

                capture_start_time = time.time()

            elapsed_time = time.time() - capture_start_time

            remaining_time = 0.5 - elapsed_time

            if remaining_time > 0:

                cv2.putText(frame,f"CAPTURING IN {remaining_time:.1f}",(width // 2 - 170, height // 2),cv2.FONT_HERSHEY_SIMPLEX,1.2,(255, 255, 255),3)

            else:

                captured_frame = frame.copy()

                cv2.imwrite("capture_image.jpg",captured_frame)

                print()
                print("==============================")
                print("PICTURE CAPTURED")
                print("==============================")
                print("Saved as capture_image.jpg")
                print()

                capture_ready = False


        # Reset capture once the four-hand condition is no longer true

        if not all_hands_valid:

            capture_start_time = None
            capture_ready = True


        cv2.imshow("capture image", frame)

        if cv2.waitKey(1) == ord('q'):
            break


cap.release()
hand.close()
cv2.destroyAllWindows()