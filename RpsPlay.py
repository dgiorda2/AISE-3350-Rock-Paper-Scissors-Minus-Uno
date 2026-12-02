"""
RPS-1 full system: camera -> hand detection -> player assignment -> strategy -> display
=====================================================================================

Hand tracking and gesture rules: <friend's name> (MediaPipe Hand Landmarker).
Strategy: rps1_strategy.py (Nash-equilibrium odds for Stage 2).

What happens, in order:
  STEP 1  Find up to 4 hands in the image and label each Rock / Paper / Scissors
  STEP 2  Split the hands between players: left half of the screen = Player One,
          right half = Player Two (a line down the middle shows the split)
  STEP 3  Ask the strategy which of OUR two hands to keep (random, using the odds)
  STEP 4  Draw the result: the hand to KEEP gets a thick box, the other says WITHDRAW

Capture setup and assumptions (state these in the report):
  * Camera faces the players; Player One's two hands on the LEFT half of the image,
    Player Two's on the RIGHT half. We are Player One unless MY_SIDE is changed.
  * Hands upright (fingers pointing up). The gesture rules compare finger heights,
    so a hand held sideways or upside down may be read wrongly or not at all.
  * Exactly 2 recognised hands on each side, otherwise no recommendation is made.

How to run:
  python RpsPlay.py                   live webcam, round after round (R reveal, N/SPACE next round, Q quit)
  python RpsPlay.py photo.jpg          analyse one saved photo (for the 5 sample images)

From a notebook:
  from RpsPlay import analyze_image
  result = analyze_image("samples/img1.jpg")      # prints + returns labels and advice

Files: needs rps1_strategy.py in the same folder. Downloads hand_landmarker.task
(Google MediaPipe model, ~8 MB) on first run.
Dependencies: opencv-python, mediapipe, numpy, scipy
"""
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
MY_SIDE = "left"                       # which half of the screen is OUR player
CAPTURE_DELAY = 0.5                    # seconds all 4 hands must be steady before capture
FLIP_CAMERA = True                     # mirror the webcam left-right (set False if it looks backwards)
WINDOW_WIDTH = 960                     # on-screen window width in pixels (smaller = smaller window)
RNG = np.random.default_rng()          # pass a seed here for repeatable tests

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

SHAPE_NAMES = {"R": "Rock", "P": "Paper", "S": "Scissors"}
SHAPE_COLORS = {"S": (255, 0, 0), "P": (0, 255, 0), "R": (0, 0, 255), None: (255, 255, 255)}  # BGR


def make_detector():
    """Load MediaPipe's hand landmark model (downloaded once)."""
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
# Gesture rules (updated version with a safety margin): in image coordinates y
# grows DOWNWARD, so "tip.y < joint.y" means the fingertip is ABOVE the joint
# = finger up. The margin means a finger must be clearly up or clearly down;
# a borderline finger gives "unknown" instead of a wrong label.
# Landmarks: 8 index tip, 12 middle tip, 16 ring tip, 20 pinky tip;
#            6/10/14/18 = the middle joint (PIP) of each finger.
# =============================================================================
GESTURE_MARGIN = 0.005                 # fraction of image height (0.005 of 720 px = ~4 px)


def finger_up(lm, tip, joint, m=GESTURE_MARGIN):
    return lm[tip].y < lm[joint].y - m


def finger_down(lm, tip, joint, m=GESTURE_MARGIN):
    return lm[tip].y > lm[joint].y + m


def scissorsDetection(lm):
    """Index + middle clearly up, ring + pinky clearly down."""
    return (finger_up(lm, 8, 6) and finger_up(lm, 12, 10)
            and finger_down(lm, 16, 14) and finger_down(lm, 20, 18))


def paperDetection(lm):
    """All four fingers clearly up."""
    return (finger_up(lm, 8, 6) and finger_up(lm, 12, 10)
            and finger_up(lm, 16, 14) and finger_up(lm, 20, 18))


def rockDetection(lm):
    """All four fingertips clearly below their middle joints (fist)."""
    return (finger_down(lm, 8, 6) and finger_down(lm, 12, 10)
            and finger_down(lm, 16, 14) and finger_down(lm, 20, 18))


def classify_hand(lm):
    """Return 'R', 'P', 'S', or None if the gesture is unclear."""
    if scissorsDetection(lm):
        return "S"
    if paperDetection(lm):
        return "P"
    if rockDetection(lm):
        return "R"
    return None


def detect_hands(frame_bgr, detector):
    """
    Run the hand model on one image.
    Returns a list of hands: {"shape": 'R'/'P'/'S'/None, "box": (x1, y1, x2, y2), "cx": centre x}
    """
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
    """
    Split hands by the middle line, then order each player's hands left -> right
    on screen. Returns (my_hands, their_hands, problem); problem is None when OK.
    """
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
    """Shapes in screen order (left hand on screen first) -> strategy recommendation."""
    my_shapes = (mine[0]["shape"], mine[1]["shape"])
    their_shapes = (theirs[0]["shape"], theirs[1]["shape"])
    return recommend(my_shapes, their_shapes, rng)


# =============================================================================
# STEP 4: draw
# =============================================================================
def draw_hands(frame, hands):
    """Label every detected hand and draw the player split (the original display)."""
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
    """Mark OUR hand to keep (thick green) and the one to withdraw, with the odds."""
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
# ONE PHOTO: steps 1 -> 4 (used by the webcam loop and for the sample images)
# =============================================================================
def analyze_frame(frame, detector, rng=RNG, verbose=True):
    """Returns a dict with the hands, any problem, the advice, and an annotated image."""
    hands = detect_hands(frame, detector)                                 # STEP 1
    mine, theirs, problem = assign_players(hands, frame.shape[1])         # STEP 2
    annotated = draw_hands(frame.copy(), hands)
    advice = None
    if problem:
        if verbose:
            print("No recommendation:", problem)
    else:
        advice = get_advice(mine, theirs, rng)                            # STEP 3
        draw_advice(annotated, mine, advice)                              # STEP 4
        if verbose:
            print_advice(mine, theirs, advice)
    return {"hands": hands, "mine": mine, "theirs": theirs, "problem": problem,
            "advice": advice, "image": annotated, "image_raw": frame}


def analyze_image(path, detector=None, rng=RNG, save_to=None):
    """Analyse one saved photo. Saves the annotated image if save_to is given."""
    frame = cv2.imread(path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    detector = detector or make_detector()
    result = analyze_frame(frame, detector, rng)
    if save_to:
        cv2.imwrite(save_to, result["image"])
    return result


# =============================================================================
# LIVE WEBCAM GAME (plays round after round until Q)
#   1. LIVE: wait for 4 clear hands, count down, take the photo.
#   2. FROZEN: the screen freezes on that photo with its boxes. Moving your
#      hands (e.g. to the keyboard) no longer changes anything.
#      The advice stays HIDDEN until R is pressed, so the opponent can't see it
#      before both players have chosen (the brief requires this).
#   3. Press N (or SPACE) to go back to the live camera for the next round.
#   Keys: R = reveal advice, N / SPACE = next round, Q = quit.
# =============================================================================
def put_help(img, text):
    """Instruction line at the top of the screen."""
    cv2.rectangle(img, (0, 70), (img.shape[1], 115), (0, 0, 0), -1)
    cv2.putText(img, text, (20, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img


def run_webcam(camera_index=0):
    detector = make_detector()
    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cv2.namedWindow("RPS-1", cv2.WINDOW_NORMAL)      # window can be resized by dragging

    capture_start = None
    captured = None                                  # None = LIVE, otherwise = FROZEN on this photo
    revealed = False
    round_number = 1
    print(f"\nRound {round_number}: show 4 hands (R = reveal, N/SPACE = next round, Q = quit)")

    while True:
        if captured is None:
            # ---------------- LIVE: look for 4 clear hands ----------------
            ok, frame = cap.read()
            if not ok:
                print("Camera frame not available")
                break
            if FLIP_CAMERA:
                frame = cv2.flip(frame, 1)           # 1 = flip left-right
            hands = detect_hands(frame, detector)
            _, _, problem = assign_players(hands, frame.shape[1])
            display = put_help(draw_hands(frame.copy(), hands),
                               f"Round {round_number}: show 4 hands      Q = quit")
            if problem is None:
                capture_start = capture_start or time.time()
                remaining = CAPTURE_DELAY - (time.time() - capture_start)
                if remaining > 0:
                    cv2.putText(display, f"CAPTURING IN {remaining:.1f}",
                                (display.shape[1] // 2 - 170, display.shape[0] // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                else:
                    # Take the photo and freeze on it
                    cv2.imwrite("capture_image.jpg", frame)
                    result = analyze_frame(frame, detector, verbose=False)
                    if result["advice"] is None:     # safety: photo didn't work, keep looking
                        print("No recommendation:", result["problem"])
                        capture_start = None
                    else:
                        captured, revealed = result, False
                        cv2.imwrite(f"round_{round_number}_result.jpg", captured["image"])
                        print("PICTURE CAPTURED (capture_image.jpg). Press R to reveal the advice.")
            else:
                capture_start = None
        else:
            # ---------------- FROZEN: show the photo, not the live camera ----------------
            if revealed:
                display = put_help(captured["image"].copy(),
                                   "N / SPACE = next round      Q = quit")
            else:
                display = put_help(draw_hands(captured["image_raw"].copy(), captured["hands"]),
                                   "Player One: press R to reveal the advice      Q = quit")

        # Shrink the picture to fit the screen (saved photos stay full size)
        scale = WINDOW_WIDTH / display.shape[1]
        cv2.imshow("RPS-1", cv2.resize(display, None, fx=scale, fy=scale))
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("r") and captured is not None and not revealed:
            revealed = True
            print_advice(captured["mine"], captured["theirs"], captured["advice"])
            print(f"Result image saved as round_{round_number}_result.jpg")
        if key in (ord("n"), ord(" ")) and captured is not None:
            captured, capture_start, revealed = None, None, False
            round_number += 1
            print(f"\nRound {round_number}: show 4 hands")

    cap.release()
    detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        out = analyze_image(sys.argv[1], save_to="result_" + os.path.basename(sys.argv[1]))
        print("Annotated image saved as", "result_" + os.path.basename(sys.argv[1]))
    else:
        run_webcam()