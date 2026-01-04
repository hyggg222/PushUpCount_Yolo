# PushUp Count with YOLOv8

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red)

## 📌 Introduction

This is an educational Computer Vision project designed to count push-up repetitions automatically using **YOLOv8 Pose Estimation**. The system analyzes body keypoints in real-time or from video inputs to track movements, verify form (body straightness), and count reps accurately.

## 🛠 Tech Stack

- **Language:** Python
- **Computer Vision:** YOLOv8 (Ultralytics), OpenCV
- **Data Processing:** NumPy, Pandas, SciPy
- **Visualization:** Matplotlib

## 🚀 Features

- **Pose Estimation:** Detects 17 body keypoints using YOLOv8.
- **Repetition Counting:** Automates push-up counting based on shoulder and elbow movements.
- **Form Analysis:** Calculates body linearity (R-squared) to ensure proper form.
- **Data Logging:** Exports keypoint data and rep counts to CSV for analysis.

## 📂 Project Structure

```
GymAI/
├── data/               # Input videos (add your test video here)
├── src/                # Source code
│   ├── body_point.py   # Main pose detection logic
│   ├── main_pushup.py  # Push-up counting application
│   └── extract_keypoint_to_csv.py # Data extraction utility
├── test_res/           # Output results (videos, CSVs)
├── requirements.txt    # Project dependencies
└── README.md           # Documentation
```

## ⚙️ Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/hyggg222/PushUpCount_Yolo.git
   cd PushUpCount_Yolo
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download YOLOv8 model:**
   The `yolov8s-pose.pt` model will be automatically downloaded on the first run.

## 📖 Usage

### Running the Push-Up Counter

To run the main application:

1.  Place your test video in the `data/` folder.
2.  Open `src/main_pushup.py` and ensure the variable `video_name` matches your video filename (default is `test_video.mp4`).
3.  Run the command:

```bash
python src/main_pushup.py
```

### Extracting Keypoints to CSV

To extract keypoints for dataset creation or analysis:

```bash
python src/extract_keypoint_to_csv.py
```

This will save the output to `test_res/keypoints_reps.csv`.

## 🧪 How to Test

1.  **Prepare a Video:** Record a video of yourself doing push-ups. Ensure your full body is visible from the side.
2.  **Add to Data Folder:** Rename the file to `test_video.mp4` and move it to the `data/` folder.
3.  **Run the Script:** Execute `python src/main_pushup.py`.
4.  **View Results:**
    - The application will open a window showing the pose detection and rep count.
    - Processed videos and CSV data will be saved in the `test_res/` folder.

## ⚠️ Disclaimer

This is a learning project created for educational purposes. The accuracy depends on the camera angle and lighting conditions.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
