import random
import wave
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd

names = ["グー", "チョキ", "パー"]
labels = ["ROCK", "SCISSORS", "PAPER"]
sounds = Path(__file__).parent / "sounds"


def play(name, draws=0):
    with wave.open(str(sounds / (name + ".wav")), "rb") as f:
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
        rate = f.getframerate()
    # あいこが続くと、少しずつ声が速くなる
    speed = 1 + min(draws, 5) * 0.06
    if draws:
        audio = audio[np.arange(0, len(audio), speed).astype(int)]
    sd.play(audio, rate, blocking=True)


def gesture(points):
    # 手首から指先までと、第2関節までの距離を比べる
    fingers = []
    for tip in [8, 12, 16, 20]:
        finger = np.linalg.norm(points[tip] - points[0])
        joint = np.linalg.norm(points[tip - 2] - points[0])
        fingers.append(finger > joint * 1.15)
    if fingers == [False, False, False, False]:
        return 0
    if fingers == [True, True, False, False]:
        return 1
    if all(fingers):
        return 2
    return None


def get_hand(camera, hands, wait_release=False):
    empty_frames = 0
    last = None
    ready_at = None
    stable_since = None
    while True:
        ok, image = camera.read()
        if not ok:
            raise RuntimeError("カメラの画像が読み込めません")
        image = cv2.flip(image, 1)
        result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        hand = None
        if result.multi_hand_landmarks:
            marks = result.multi_hand_landmarks[0]
            h, w = image.shape[:2]
            points = np.array([[p.x * w, p.y * h] for p in marks.landmark])
            hand = gesture(points)
            for x, y in points.astype(int):
                cv2.circle(image, (x, y), 4, (70, 240, 170), -1)
        # あいこの後は、前の手が画面から消えるまで待つ
        if wait_release:
            empty_frames = 0 if result.multi_hand_landmarks else empty_frames + 1
            if empty_frames >= 3:
                wait_release = False
            hand = None
        now = time.monotonic()
        if wait_release:
            label = "Move hand out"
        else:
            if ready_at is None:
                ready_at = now + 2
            if now < ready_at:
                label = f"Get ready: {ready_at - now:.1f}s"
                hand = None
            elif hand is None:
                label = "Show one hand"
            else:
                if hand != last:
                    stable_since = now
                left = max(0, 1.0 - (now - stable_since))
                label = f"{labels[hand]}  Hold: {left:.1f}s"
        last = hand
        cv2.rectangle(image, (0, 0), (image.shape[1], 65), (25, 25, 25), -1)
        cv2.putText(image, label + "    Q: quit", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (70, 240, 170), 2)
        cv2.imshow("Janken", image)
        if cv2.waitKey(10) in [27, ord("q"), ord("Q")] or cv2.getWindowProperty("Janken", cv2.WND_PROP_VISIBLE) < 1:
            return None
        if hand is not None and left == 0:
            return hand, image


def game(camera, hands):
    draws = 0
    while True:
        pc = random.randrange(3)
        play("start" if draws == 0 else "draw", draws)
        shot = get_hand(camera, hands, wait_release=draws > 0)
        if shot is None:
            return
        user, image = shot
        print("あなた：", names[user], " PC：", names[pc])
        if user == pc:
            outcome = "DRAW"
        elif (user, pc) in [(0, 1), (1, 2), (2, 0)]:
            outcome = "YOU WIN!"
        else:
            outcome = "YOU LOSE!"
        cv2.rectangle(image, (0, 0), (image.shape[1], 115), (25, 25, 25), -1)
        cv2.putText(image, f"You: {labels[user]}    PC: {labels[pc]}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(image, outcome, (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (70, 240, 170), 3)
        cv2.imshow("Janken", image)
        cv2.waitKey(1)
        if user == pc:
            draws += 1
            print(f"あいこ {draws}回目！ 一度手を画面の外に出してから、もう一度出してください")
        elif outcome == "YOU WIN!":
            print("あなたの勝ち！")
            play("win")
        else:
            print("あなたの負け！")
            play("lose")
        end = time.monotonic() + 2
        while time.monotonic() < end:
            if cv2.waitKey(25) in [27, ord("q"), ord("Q")] or cv2.getWindowProperty("Janken", cv2.WND_PROP_VISIBLE) < 1:
                return
        if user == pc:
            continue
        return


if __name__ == "__main__":
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise SystemExit("カメラの使用許可を確認してください")
        with mp.solutions.hands.Hands(max_num_hands=1) as hands:
            game(camera, hands)
    finally:
        camera.release()
        cv2.destroyAllWindows()
