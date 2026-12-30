# Human Anomaly Detection

Real-time detection of people, weapons and **people carrying weapons** in a live camera feed, using a custom-trained YOLOv5 model. A person holding a weapon is flagged as an anomaly the moment they appear on screen, which makes this a starting point for automated security monitoring.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![YOLOv5](https://img.shields.io/badge/YOLOv5-111F68?style=flat-square&logo=yolo&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square)

## What it detects

| Class | Meaning |
|---|---|
| `person` | A person |
| `weapon` | A weapon on its own |
| `person_with_weapon` | A person carrying a weapon: **the anomaly** |
| `nitin` | A custom identity class used while testing |

## How it works

1. Frames from the camera are passed to a YOLOv5 detection model (`best.pt`), trained on a custom dataset in Google Colab.
2. Each frame is labelled with bounding boxes, class names and confidence scores. Detections below 50% confidence are ignored.
3. The labelled video is shown live in a window.

## Run it

You need Python 3.8 or later and a webcam.

```bash
git clone https://github.com/SNitinChowdary/Human-Anomaly-Detection.git
cd Human-Anomaly-Detection
pip install -r requirements.txt
python run.py
```

`run.py` starts the webcam demo. It runs:

```bash
python detect.py --weights best.pt --img 640 --conf 0.5 --source 0
```

To run on something other than the webcam, change `--source`. You can give it an image (`photo.jpg`), a video (`video.mp4`), a folder of images, or a stream URL. Results are saved under `runs/detect/`.

## Project structure

| File | Purpose |
|---|---|
| `best.pt` | The trained model weights |
| `run.py` | One-command webcam demo |
| `detect.py` | Runs detection on a camera, image, video or stream |
| `train.py`, `val.py`, `export.py` | Train, validate and export models (from YOLOv5) |
| `requirements.txt` | Python dependencies |

## Credits and license

Built on [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) and released under the same **AGPL-3.0** license (see [`LICENSE`](LICENSE)). For the full YOLOv5 documentation, see [docs.ultralytics.com/yolov5](https://docs.ultralytics.com/yolov5/). `README.zh-CN.md` is the original YOLOv5 README in Chinese.
