# Face Recognition MVP

A simple real-time face recognition application using OpenCV and the `face_recognition` library.

## Features

- Live webcam stream with face detection
- Recognizes known faces from a local image dataset
- Displays the person's name (or "Unknown") with a colored bounding box
- Processes every 2nd frame for better performance
- Supports multiple faces in the same frame

## Requirements

- Python 3.8+
- A webcam
- [CMake](https://cmake.org/) and a C++ compiler (required by `dlib`, a dependency of `face_recognition`)

## Installation

### 1. Install system dependencies

**Ubuntu / Debian:**
```bash
sudo apt-get update && sudo apt-get install -y cmake build-essential libopenblas-dev liblapack-dev
```

**macOS:**
```bash
brew install cmake
```

**Windows:** Install [CMake](https://cmake.org/download/) and [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/).

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

## Dataset Setup

Organize your face images in the `dataset/` folder. Each sub-folder name becomes the recognized person's name.

```
dataset/
├── ayoub/
│   ├── img1.jpg
│   └── img2.jpg
└── john/
    └── img1.jpg
```

- Add **at least one clear photo** per person (frontal face works best).
- More photos per person improves recognition accuracy.
- Supported formats: `.jpg`, `.jpeg`, `.png`

## Run the Application

```bash
python face_recognition_app.py
```

- A webcam window will open with real-time face detection.
- **Green box** = recognized person (name displayed).
- **Red box** = unknown person.
- Press **`q`** to quit.

## Project Structure

```
.
├── face_recognition_app.py   # Main application script
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── dataset/                  # Face image database
    ├── ayoub/
    │   └── img1.jpg
    └── john/
        └── img1.jpg
```

## Configuration

You can tweak these constants at the top of `face_recognition_app.py`:

| Constant      | Default | Description                                              |
|---------------|---------|----------------------------------------------------------|
| `DATASET_DIR` | `dataset` | Path to the folder containing known face images        |
| `TOLERANCE`   | `0.5`   | Match sensitivity (lower = stricter, higher = looser)    |
