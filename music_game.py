import colorsys
import math
import queue
import random
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
import sounddevice as sd
# var
SAMPLE_RATE = 44100
PINCH_RATIO = 0.32
RELEASE_RATIO = 0.46
MIN_LENGTH = 55
HIT_MARGIN = 7
DRAG_DISTANCE = 18
HIT_COOLDOWN = 0.18
MAX_STRINGS = 16
ENDPOINT_RADIUS = 32

# distance between tow dots
def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def landmark_point(landmarks, index, width, height):
    p = landmarks[index]
    return (int(p.x * width), int(p.y * height))


def pinch_ratio(landmarks, width, height):
    thumb = landmark_point(landmarks, 4, width, height)
    index = landmark_point(landmarks, 8, width, height)
    wrist = landmark_point(landmarks, 0, width, height)
    middle_base = landmark_point(landmarks, 9, width, height)
    return distance(thumb, index) / max(distance(wrist, middle_base), 1)


def segment_distance(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1)
    t = max(0.0, min(1.0, t))
    return distance(p, (a[0] + t * dx, a[1] + t * dy))


def signed_distance(p, a, b):
    return ((b[0] - a[0]) * (p[1] - a[1]) -
            (b[1] - a[1]) * (p[0] - a[0])) / max(distance(a, b), 1)


def crossed_string(previous, current, a, b):
    d0 = signed_distance(previous, a, b)
    d1 = signed_distance(current, a, b)
    if d0 * d1 >= 0:
        return False
    t = d0 / (d0 - d1)
    hit = (previous[0] + t * (current[0] - previous[0]),
           previous[1] + t * (current[1] - previous[1]))
    dx, dy = b[0] - a[0], b[1] - a[1]
    u = ((hit[0] - a[0]) * dx + (hit[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1)
    return 0 <= u <= 1


def random_color(strings):
    hues = [colorsys.rgb_to_hsv(s.color[2] / 255, s.color[1] / 255,
                                s.color[0] / 255)[0] for s in strings]
    candidates = [random.random() for _ in range(32)]
    def separation(hue):
        return min((min(abs(hue - h), 1 - abs(hue - h)) for h in hues), default=1)
    hue = max(candidates, key=separation)
    r, g, b = colorsys.hsv_to_rgb(hue, 0.98, 1.0)    
    return (int(b * 255), int(g * 255), int(r * 255))


def note_frequency(length):
    # Map screen length to a pentatonic scale, from high to low.
    notes = [84, 81, 79, 76, 74, 72, 69, 67, 64, 62, 60]
    position = max(0.0, min(1.0, (length - 55) / 450))
    midi = notes[round(position * (len(notes) - 1))]
    return 440.0 * 2 ** ((midi - 69) / 12)


def make_sound(frequency, strength):
    t = np.arange(int(SAMPLE_RATE * 1.2), dtype=np.float32) / SAMPLE_RATE
    wave = (np.sin(2 * np.pi * frequency * t) * np.exp(-4 * t)
            + 0.35 * np.sin(2 * np.pi * frequency * 2 * t) * np.exp(-7 * t)
            + 0.15 * np.sin(2 * np.pi * frequency * 3 * t) * np.exp(-10 * t))
    attack = np.minimum(t / 0.006, 1.0)
    return (wave * attack * (0.16 + 0.18 * strength)).astype(np.float32)


class AudioEngine:
    def __init__(self):
        self.pending = queue.SimpleQueue()
        self.voices = []

    def play(self, frequency, strength):
        self.pending.put(make_sound(frequency, strength))

    def callback(self, outdata, frames, time_info, status):
        while not self.pending.empty():
            self.voices.append((self.pending.get(), 0))
        mix = np.zeros(frames, dtype=np.float32)
        remaining = []
        for wave, offset in self.voices:
            count = min(frames, len(wave) - offset)
            mix[:count] += wave[offset:offset + count]
            if offset + count < len(wave):
                remaining.append((wave, offset + count))
        self.voices = remaining
        outdata[:, 0] = np.tanh(mix)


@dataclass
class MusicalString:
    a: tuple
    b: tuple
    color: tuple
    last_hit: float = -100.0
    anchor: tuple = None

    def draw(self, frame, now):
        age = now - self.last_hit

        dx = self.b[0] - self.a[0]
        dy = self.b[1] - self.a[1]
        length = max(distance(self.a, self.b), 1)

        duration = 6
        active = 0 <= age < duration

        intensity = 0.0
        points = []
        # sum time of music
        if active:
            fade_in = min(1.0, age / 0.04)
            fade_out = 1.0 - age / duration

            intensity = (
                fade_in
                * fade_out
                * math.exp(-1.2 * age)
            )

            amplitude = (
                40
                * math.exp(-3.5 * age)
                * fade_in
                * fade_out
            )

        # تكوين شكل الوتر نفسه
        for i in range(101):
            u = i / 100

            offset = 0.0

            if active:
                wave = math.sin(
                    8 * math.pi * u
                    - 2 * math.pi * 3 * age
                )

                # تثبيت طرفي الوتر
                envelope = math.sin(math.pi * u)

                offset = amplitude * wave * envelope

            x = (
                self.a[0]
                + u * dx
                - (dy / length) * offset
            )

            y = (
                self.a[1]
                + u * dy
                + (dx / length) * offset
            )

            points.append((int(x), int(y)))

        pts = np.array(points, dtype=np.int32)

        if active and intensity > 0:

            x, y, w, h = cv2.boundingRect(pts)

            height, width = frame.shape[:2]

            padding = 25

            x0 = max(0, x - padding)
            y0 = max(0, y - padding)

            x1 = min(width, x + w + padding)
            y1 = min(height, y + h + padding)

            if x1 > x0 and y1 > y0:

                roi = frame[y0:y1, x0:x1]

                local_pts = pts - np.array(
                    [x0, y0],
                    dtype=np.int32
                )

                glow = np.zeros_like(roi)

                # draw light
                cv2.polylines(
                    glow,
                    [local_pts],
                    False,
                    self.color,
                    9,
                    cv2.LINE_AA
                )

                # تنعيم الضوء
                glow = cv2.GaussianBlur(
                    glow,
                    (25, 25),
                    0
                )

                # إضافة الإضاءة تدريجيًا
                cv2.addWeighted(
                    roi,
                    1.0,
                    glow,
                    0.7 * intensity,
                    0,
                    dst=roi
                )

        # color of line 
        base_color = np.array(
            self.color,
            dtype=np.float32
        ) * 0.65

        # light of line 
        bright_color = np.array(
            self.color,
            dtype=np.float32
        ) * 0.8 + 255 * 0.2

        draw_color = (
            base_color * (1.0 - intensity)
            + bright_color * intensity
        )

        draw_color = tuple(
            int(c) for c in draw_color
        )

        cv2.polylines(
            frame,
            [pts],
            False,
            draw_color,
            2,
            cv2.LINE_AA
        )

        # draw line 
        for endpoint in (self.a, self.b):

            cv2.circle(
                frame,
                endpoint,
                4,
                draw_color,
                -1,
                cv2.LINE_AA
            )
    def check_hit(self, finger, now, audio):
        side = signed_distance(finger, self.a, self.b)
        if abs(side) < HIT_MARGIN:
            return
        if self.anchor is not None:
            if crossed_string(self.anchor, finger, self.a, self.b) and now - self.last_hit > HIT_COOLDOWN:
                speed = distance(self.anchor, finger)
                strength = min(1.0, max(0.15, speed / 80))
                audio.play(note_frequency(distance(self.a, self.b)), strength)
                self.last_hit = now
        self.anchor = finger


def nearest_string(point, strings):
    if not strings:
        return None
    candidate = min(strings, key=lambda s: segment_distance(point, s.a, s.b))
    return candidate if segment_distance(point, candidate.a, candidate.b) <= DRAG_DISTANCE else None


def move_string(string, delta, width, height):
    dx = max(-min(string.a[0], string.b[0]), min(delta[0], width - 1 - max(string.a[0], string.b[0])))
    dy = max(-min(string.a[1], string.b[1]), min(delta[1], height - 1 - max(string.a[1], string.b[1])))
    string.a = (string.a[0] + dx, string.a[1] + dy)
    string.b = (string.b[0] + dx, string.b[1] + dy)
    string.anchor = None


def nearest_endpoint(point, strings):
    best_string = None
    best_endpoint = None
    best_distance = ENDPOINT_RADIUS

    for string in strings:
        for endpoint in ("a", "b"):
            position = getattr(string, endpoint)
            d = distance(point, position)

            if d <= best_distance:
                best_distance = d
                best_string = string
                best_endpoint = endpoint

    return best_string, best_endpoint


def resize_string(string, endpoint, point):
    other = string.b if endpoint == "a" else string.a

    if distance(point, other) < MIN_LENGTH:
        return

    setattr(string, endpoint, point)
    string.anchor = None

def main():
    WINDOW_WIDTH = 720
    WINDOW_HEIGHT = 720
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    # camera.set(cv2.CAP_PROP_FPS, 60)
    if not camera.isOpened():

        camera.release()
        raise RuntimeError("Could not open camera")

    strings = []
    audio = AudioEngine()

    gestures = {}
    anchors = {}

    try:
        with mp.solutions.hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        ) as hands, sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=audio.callback
        ):

            while True:
                ok, frame = camera.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]

                result = hands.process(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )

                now = time.monotonic()
                detected = set()
                hand_data = []

            
                if result.multi_hand_landmarks:
                    for i, hand in enumerate(
                        result.multi_hand_landmarks
                    ):
                        label = result.multi_handedness[
                            i
                        ].classification[0].label

                        detected.add(label)

                        landmarks = hand.landmark

                        finger = landmark_point(
                            landmarks, 8, width, height
                        )

                        thumb = landmark_point(
                            landmarks, 4, width, height
                        )

                        midpoint = (
                            (finger[0] + thumb[0]) // 2,
                            (finger[1] + thumb[1]) // 2
                        )

                        ratio = pinch_ratio(
                            landmarks, width, height
                        )

                        hand_data.append(
                            (label, finger, thumb, midpoint, ratio)
                        )
                        # for show land marks of hand
                        mp.solutions.drawing_utils.draw_landmarks(
                            frame,
                            hand,
                            mp.solutions.hands.HAND_CONNECTIONS,
                            mp.solutions.drawing_utils.DrawingSpec(
                                color=(0, 255, 100),
                                thickness=1,
                                circle_radius=2
                            ),
                            mp.solutions.drawing_utils.DrawingSpec(
                                color=(255, 100, 0),
                                thickness=1
                            )
                        )

                
                for label in list(gestures):
                    if label not in detected:
                        del gestures[label]

                new_anchors = {}

                for label, finger, thumb, midpoint, ratio in hand_data:

                    state = gestures.setdefault(label, {
                        "pinching": False,
                        "mode": None,
                        "target": None,
                        "endpoint": None,
                        "start": None,
                        "previous": None
                    })

                    
                    if not state["pinching"] and ratio < PINCH_RATIO:
                        state["pinching"] = True
                        state["start"] = midpoint
                        state["previous"] = midpoint

                        target, endpoint = nearest_endpoint(
                            midpoint, strings
                        )

                        if target is not None:
                            # bolck both hand to catch the same end of line
                            busy = any(
                                g["target"] is target and
                                (
                                    g["mode"] == "move" or
                                    g["endpoint"] == endpoint
                                )
                                for other_label, g in gestures.items()
                                if other_label != label
                                and g["pinching"]
                            )

                            if not busy:
                                state["mode"] = "resize"
                                state["target"] = target
                                state["endpoint"] = endpoint
                            else:
                                state["mode"] = "idle"

                        else:
                            target = nearest_string(
                                midpoint, strings
                            )

                            busy = any(
                                g["target"] is target
                                for other_label, g in gestures.items()
                                if other_label != label
                                and g["pinching"]
                            )

                            if target is not None and not busy:
                                state["mode"] = "move"
                                state["target"] = target
                            elif target is None:
                                state["mode"] = "draw"
                            else:
                                state["mode"] = "idle"

                    # open finger
                    elif state["pinching"] and ratio > RELEASE_RATIO:

                        if state["mode"] == "draw":
                            start = state["start"]

                            if (
                                distance(start, midpoint) >= MIN_LENGTH
                                and len(strings) < MAX_STRINGS
                            ):
                                strings.append(
                                    MusicalString(
                                        start,
                                        midpoint,
                                        random_color(strings)
                                    )
                                )

                        state.update({
                            "pinching": False,
                            "mode": None,
                            "target": None,
                            "endpoint": None,
                            "start": None,
                            "previous": None
                        })

                    # pinch
                    if state["pinching"]:

                        if state["mode"] == "resize":
                            resize_string(
                                state["target"],
                                state["endpoint"],
                                midpoint
                            )

                        elif state["mode"] == "move":
                            previous = state["previous"]

                            delta = (
                                midpoint[0] - previous[0],
                                midpoint[1] - previous[1]
                            )

                            move_string(
                                state["target"],
                                delta,
                                width,
                                height
                            )

                            state["previous"] = midpoint

                        elif state["mode"] == "draw":
                            cv2.line(
                                frame,
                                state["start"],
                                midpoint,
                                (0, 255, 255),
                                3,
                                cv2.LINE_AA
                            )

                    # shake line by index finger
                    else:
                        for string in strings:

                            being_edited = any(
                                g["pinching"] and
                                g["target"] is string
                                for g in gestures.values()
                            )

                            if being_edited:
                                continue

                            key = (label, id(string))
                            anchor = anchors.get(key)

                            side = signed_distance(
                                finger, string.a, string.b
                            )

                            if abs(side) < HIT_MARGIN:
                                if anchor is not None:
                                    new_anchors[key] = anchor
                                continue

                            if anchor is not None:
                                if (
                                    crossed_string(
                                        anchor,
                                        finger,
                                        string.a,
                                        string.b
                                    )
                                    and now - string.last_hit > HIT_COOLDOWN
                                ):
                                    length = distance(
                                        string.a, string.b
                                    )

                                    strength = min(
                                        1.0,
                                        max(
                                            0.15,
                                            distance(anchor, finger) / 80
                                        )
                                    )

                                    audio.play(
                                        note_frequency(length),
                                        strength
                                    )

                                    string.last_hit = now

                            new_anchors[key] = finger

                    # cv2.circle(
                    #     frame,
                    #     midpoint,
                    #     7,
                    #     (0, 255, 255),
                    #     -1,
                    #     cv2.LINE_AA
                    # )
                    # 
                    cv2.circle(
                        frame, finger, 8,
                        (0, 255, 0), -1, cv2.LINE_AA
                    )

                    
                    cv2.circle(
                        frame, thumb, 8,
                        (255, 0, 255), -1, cv2.LINE_AA
                    )
                anchors = new_anchors

                # paint line 
                for string in strings:
                    string.draw(frame, now)

                    # for lenght of line
                    length = distance(string.a, string.b)
                    frequency = note_frequency(length)

                    text = f"{length:.0f}px | {frequency:.1f}Hz"

                    cv2.putText(
                        frame,
                        text,
                        (string.a[0] + 8, max(20, string.a[1] - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        string.color,
                        1,
                        cv2.LINE_AA
                    )

                # cv2.putText(
                #     frame,
                #     "Two hands: pinch endpoints | C: clear | Q: quit",
                #     (12, 25),
                #     cv2.FONT_HERSHEY_SIMPLEX,
                #     0.5,
                #     (255, 255, 255),
                #     2,
                #     cv2.LINE_AA
                # )

                cv2.imshow("air_music__", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                if key == ord("c"):
                    strings.clear()
                    gestures.clear()
                    anchors.clear()

    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
