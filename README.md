# smart-classroom-automation
AI-powered classroom automation using YOLOv8: detects people and simulates fan and light control.
## Tech Stack
Python, YOLOv8, OpenCV, PySide6

## How to Run
pip install -r requirements.txt
python main.py

## Algorithm
1. Load the trained YOLOv8 model.
2. Read a photo or camera frame.
3. Detect and count people.
4. If the count is above 0, show fan and light ON; otherwise OFF.
5. Display the boxes, count and status.

## Dataset
From Roboflow (see the dataset README files).
