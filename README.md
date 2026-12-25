# Air Music

A webcam-based musical instrument. Draw colorful virtual strings with your hands and pluck them with your index finger to play sounds.

## Requirements

- Python
- Webcam and speakers or headphones
- OpenCV, MediaPipe, NumPy, and SoundDevice

## Installation

Open a terminal in the project folder and install the libraries.

```bash
pip install opencv-python mediapipe numpy sounddevice
```

## Run

Save the code as `air_music.py`, then run:

```bash
python air_music.py
```

The webcam window will open. This code uses the Windows DirectShow camera backend.

## Controls

- Pinch your thumb and index finger together, move your hand, then release to draw a string.
- Pinch a string to move it.
- Pinch an endpoint to resize the string.
- Move your index finger across a string to play it.
- Press `C` to clear all strings.
- Press `Q` to quit.

Longer strings generally play lower notes. You can create up to 16 strings.
