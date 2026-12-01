import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

from rps1_strategy import recommend


# =============================================================================
# SETUP
# =============================================================================
MY_SIDE = "left"
CAPTURE_DELAY = 0.5
WINDOW_WIDTH = 960
RNG = np.random.default_rng()

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

SHAPE_NAMES = {"R": "Rock", "P": "Paper", "S": "Scissors"}
SHAPE_COLORS = {"S": (255, 0, 0), "P": (0, 255, 0), "R": (0, 0, 255), None: (255, 255, 255)}


def make_detector():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=4,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


# =============================================================================
# STEP 1: find the hands and label each one
# =============================================================================
def scissorsDetection(lm):

    margin = 0.005

    if lm[8].y < lm[6].y - margin:
        if lm[12].y < lm[10].y - margin:
            if lm[16].y > lm[14].y + margin:
                if lm[20].y > lm[18].y + margin:
                    return True

    return False


def paperDetection(lm):

    margin = 0.005

    if lm[8].y < lm[6].y - margin:
        if lm[12].y < lm[10].y - margin:
            if lm[16].y < lm[14].y - margin:
                if lm[20].y < lm[18].y - margin:
                    return True

    return False


def rockDetection(lm):

    margin = 0.005

    if lm[8].y > lm[6].y + margin:
        if lm[12].y > lm[10].y + margin:
            if lm[16].y > lm[14].y + margin:
                if lm[20].y > lm[18].y + margin:
                    return True

    return False


def classify_hand(lm):
    if scissorsDetection(lm):
        return "S"
    if paperDetection(lm):
        return "P"
    if rockDetection(lm):
        return "R"
    return None


def detect_hands(frame_bgr, detector):
    height, width = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    hands = []
    for lm in result.hand_landmarks:
        xs = [int(p.x * width) for p in lm]
        ys = [int(p.y * height) for p in lm]
        box = (min(xs), min(ys), max(xs), max(ys))
        hands.append({"shape": classify_hand(lm), "box": box, "cx": (box[0] + box[2]) / 2})
    return hands


# =============================================================================
# STEP 2: whose hands are whose
# =============================================================================
def assign_players(hands, width):
    left = sorted([h for h in hands if h["cx"] < width / 2], key=lambda h: h["cx"])
    right = sorted([h for h in hands if h["cx"] >= width / 2], key=lambda h: h["cx"])
    mine, theirs = (left, right) if MY_SIDE == "left" else (right, left)

    if len(mine) != 2 or len(theirs) != 2:
        return mine, theirs, (f"Need 2 hands per player, found {len(mine)} (us) "
                              f"and {len(theirs)} (opponent)")
    if any(h["shape"] is None for h in mine + theirs):
        return mine, theirs, "At least one hand's gesture is unclear"
    return mine, theirs, None


# =============================================================================
# STEP 3: ask the strategy which hand to keep
# =============================================================================
def get_advice(mine, theirs, rng=RNG):
    my_shapes = (mine[0]["shape"], mine[1]["shape"])
    their_shapes = (theirs[0]["shape"], theirs[1]["shape"])
    return recommend(my_shapes, their_shapes, rng)


# =============================================================================
# STEP 4: draw
# =============================================================================
def draw_hands(frame, hands):
    height, width = frame.shape[:2]
    for h in hands:
        x1, y1, x2, y2 = h["box"]
        color = SHAPE_COLORS[h["shape"]]
        label = SHAPE_NAMES.get(h["shape"], "No Gesture/Unknown Gesture")
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.line(frame, (width // 2, 0), (width // 2, height), (0, 0, 0), 10)
    cv2.putText(frame, "Player One", (width // 6, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    cv2.putText(frame, "Player Two", (int(width * 0.67), 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)
    return frame


def draw_advice(frame, mine, advice):
    height, width = frame.shape[:2]
    for i, h in enumerate(mine):
        x1, y1, x2, y2 = h["box"]
        keep = (i == advice["keep_index"])
        color = (0, 200, 0) if keep else (128, 128, 128)
        cv2.rectangle(frame, (x1 - 6, y1 - 6), (x2 + 6, y2 + 6), color, 8 if keep else 3)
        word = "KEEP" if keep else "WITHDRAW"
        cv2.putText(frame, f"{word} ({advice['probs'][i]:.0%})", (x1, y2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
    cv2.rectangle(frame, (0, height - 50), (width, height), (0, 0, 0), -1)
    cv2.putText(frame, f"Keep {SHAPE_NAMES[advice['keep_shape']]}  |  expected payoff "
                f"{advice['value']:+.2f}", (20, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return frame


def print_advice(mine, theirs, advice):
    side = ["on the LEFT", "on the RIGHT"]
    print(f"Us:       {SHAPE_NAMES[mine[0]['shape']]} (left) + {SHAPE_NAMES[mine[1]['shape']]} (right)")
    print(f"Opponent: {SHAPE_NAMES[theirs[0]['shape']]} (left) + {SHAPE_NAMES[theirs[1]['shape']]} (right)")
    print(f"Keep probabilities: {SHAPE_NAMES[mine[0]['shape']]} {advice['probs'][0]:.3f}, "
          f"{SHAPE_NAMES[mine[1]['shape']]} {advice['probs'][1]:.3f}")
    print(f"Expected payoff: {advice['value']:+.3f}")
    k = advice["keep_index"]
    print(f">>> KEEP the hand {side[k]} of the screen ({SHAPE_NAMES[advice['keep_shape']]}), "
          f"withdraw the other ({SHAPE_NAMES[advice['withdraw_shape']]})")


# =============================================================================
# ONE PHOTO: steps 1 -> 4
# =============================================================================
def analyze_frame(frame, detector, rng=RNG, verbose=True):
    hands = detect_hands(frame, detector)
    mine, theirs, problem = assign_players(hands, frame.shape[1])
    annotated = draw_hands(frame.copy(), hands)
    advice = None
    if problem:
        if verbose:
            print("No recommendation:", problem)
    else:
        advice = get_advice(mine, theirs, rng)
        draw_advice(annotated, mine, advice)
        if verbose:
            print_advice(mine, theirs, advice)
    return {"hands": hands, "mine": mine, "theirs": theirs, "problem": problem,
            "advice": advice, "image": annotated}


def analyze_image(path, detector=None, rng=RNG, save_to=None):
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    detector = detector or make_detector()
    result = analyze_frame(frame, detector, rng)
    if save_to:
        cv2.imwrite(save_to, result["image"])
    return result


# =============================================================================
# LIVE WEBCAM GAME
# =============================================================================
def run_webcam(camera_index=0):
    detector = make_detector()
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow("RPS-1", cv2.WINDOW_NORMAL)
    capture_start = None
    captured = None

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera frame not available")
            break

        frame = cv2.flip(frame, 1)

        if captured is None:
            hands = detect_hands(frame, detector)
            _, _, problem = assign_players(hands, frame.shape[1])
            display = draw_hands(frame.copy(), hands)

            if problem is None:
                capture_start = capture_start or time.time()
                remaining = CAPTURE_DELAY - (time.time() - capture_start)

                if remaining > 0:
                    cv2.putText(display, f"CAPTURING IN {remaining:.1f}",
                                (display.shape[1] // 2 - 170, display.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                else:
                    cv2.imwrite("capture_image.jpg", frame)
                    print("\nPICTURE CAPTURED (saved as capture_image.jpg)")
                    captured = analyze_frame(frame, detector, verbose=False)
                    revealed = False

                    if captured["advice"] is None:
                        print("No recommendation:", captured["problem"])
                        captured, capture_start = None, None
            else:
                capture_start = None

        else:
            if revealed:
                display = captured["image"].copy()
            else:
                display = draw_hands(frame.copy(), captured["hands"])
                cv2.putText(display, "Advice ready: Player One press R to reveal",
                            (40, display.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (255, 255, 255), 2)

        scale = WINDOW_WIDTH / display.shape[1]
        cv2.imshow("RPS-1", cv2.resize(display, None, fx=scale, fy=scale))

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("r") and captured is not None and not revealed:
            revealed = True
            print_advice(captured["mine"], captured["theirs"], captured["advice"])

        if key == ord("n"):
            captured, capture_start = None, None

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        out = analyze_image(sys.argv[1], save_to="result_" + os.path.basename(sys.argv[1]))
        print("Annotated image saved as", "result_" + os.path.basename(sys.argv[1]))
    else:
        run_webcam()