import cv2
from ultralytics import YOLO
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
import time
import os

m_plot=0
m = 0
b = 0
r_sq = 0

rep_count = 0
frame_count = 0
old_num_peaks = 0

slope_dict = {}
slope_emas_dict = {}

pose_model = YOLO("yolov8s-pose.pt")

keypoint_names = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

fig, ax = plt.subplots()
plt.ion()

def linear_regression(keypoint_name_list):
    x_data = []
    y_data = []

    for keypoint in keypoint_name_list:
        x_data.append(keypoint_dict[keypoint]["x"])
        y_data.append(keypoint_dict[keypoint]["y"])

    N = len(x_data)
    sum_x = sum(x_data)
    sum_y = sum(y_data)
    sum_xy = sum(x*y for x, y in zip(x_data, y_data))
    sum_xx = sum(x*x for x in x_data)
    sum_yy = sum(y*y for y in y_data)

    slope = (N * sum_xy - sum_x * sum_y) / (N * sum_xx - sum_x**2)
    intercept = (sum_y - slope * sum_x) / N

    numerator = (N * sum_xy - sum_x * sum_y)**2
    denominator = (N * sum_xx - sum_x**2) * (N * sum_yy - sum_y**2)
    
    if denominator == 0:
        r_squared = None
    else:
        r_squared = numerator / denominator

    return slope, intercept , r_squared

def ema_filter(dict_name):
    alpha = 0.3
    ema_value = None
    ema_values = {}

    for frame_number, value in sorted(dict_name.items()):
        if np.isnan(value):
            ema_values[frame_number] = np.nan
            continue

        if ema_value is None:
            ema_value = value
        else:
            ema_value = alpha * value + (1 - alpha) * ema_value

        ema_values[frame_number] = ema_value

    return ema_values

video_name = "test_video.mp4"
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video_path = os.path.join(base_dir, "data", video_name)
cap = cv2.VideoCapture(video_path)

cap.set(cv2.CAP_PROP_FPS, 10)

ret , frame = cap.read()
if not ret:
    print("Failed to read video")
    exit()
    
height, width, channels = frame.shape
new_height = height + 100

while cap.isOpened():
    frame_count += 1
    success, frame = cap.read()

    if success:
        pose_results = pose_model(frame, verbose=False, conf=0.5)

        for person in pose_results:
            keypoints = person.keypoints.data[0]
            keypoint_dict = {}
            for keypoint, name in zip(keypoints, keypoint_names):
                x, y, probability = keypoint
                keypoint_dict[name] = {
                    "x": x.item(),
                    "y": y.item(),
                    "probability": probability.item(),
                }
           
        probability_threshold = 0.3

        required_keypoints_right = ["right_hip", "right_shoulder"]
        required_keypoints_lower = ["right_ankle", "right_knee"]

        missing_keypoints = []

        for keypoint in required_keypoints_right:
            if keypoint not in keypoint_dict or keypoint_dict[keypoint]["probability"] < probability_threshold:
                missing_keypoints.append(keypoint)

        if missing_keypoints != []:
            null = np.nan
            slope_dict[frame_count] = null 
            slope_emas_dict[frame_count] = null
          
        else:
            if "right_ankle" in keypoint_dict and keypoint_dict["right_ankle"]["probability"] >= probability_threshold:
                m, b, r_sq = linear_regression(required_keypoints_right + ["right_ankle"])
            elif "right_knee" in keypoint_dict and keypoint_dict["right_knee"]["probability"] >= probability_threshold:
                m, b, r_sq = linear_regression(required_keypoints_right + ["right_knee"])
            else:
                null = np.nan
                slope_dict[frame_count] = null 
                slope_emas_dict[frame_count] = null

        m_plot = m
        m = abs(m)

        slope_tolerance = 0.5
        if m < slope_tolerance and m > -slope_tolerance:
            slope_dict[frame_count] = m
            slope_emas_dict[frame_count] = ema_filter(slope_dict)[frame_count]
        else:
            null = np.nan
            slope_dict[frame_count] = null 

        slope_peak_list = list(slope_emas_dict.values())
        slope_peak_array = np.array(slope_peak_list)

        peaks , _ = find_peaks(slope_peak_array, prominence=0.1)
        
        peaks = peaks + 3

        num_peaks = len(peaks)

        if num_peaks > old_num_peaks:
            rep_count += 1
    
        old_num_peaks = len(peaks)

        sig_fig = 3
        m = round(m, sig_fig)
        b = round(b, sig_fig)
        r_sq = round(r_sq, sig_fig)
        
        height, width, _ = frame.shape
        center_height = height // 2
        center_width = width // 2

        pose_annotated_frame = person.plot()

        new_frame = np.zeros((new_height, width, channels), dtype=np.uint8)

        new_frame[:height, :width] = pose_annotated_frame

        cv2.rectangle(new_frame, (0, height), (width, new_height), (33,33,33), -1)

        x1 = int((width/2)+(0.1*width))
        x2 = int((width/2)-(0.1*width))
    
        if r_sq > 0.8:
            cv2.rectangle(new_frame, (x1, height), (x2, new_height), (12,231,12), -1)
        else:
            cv2.rectangle(new_frame, (x1, height), (x2, new_height), (12,12,231), -1)

        text = "Straightness: {}".format(r_sq) 
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
        text_x = x1 + 20
        text_y = height + 40
        cv2.putText(
            new_frame,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        text = "Angle: {}".format(m)
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
        text_x = x1 + 20
        text_y = height + 80
        cv2.putText(
            new_frame,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        text = "Rep Counter: {}".format(rep_count)
        text_x = 30
        text_y = int(height + 60)
        cv2.putText(
            new_frame,
            text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        null = np.nan
        if m_plot is not null and b is not null:
            if r_sq > 0.8:
                cv2.line(
                    new_frame,
                    (0, int(b)),
                    (width, int(m_plot * width + b)),
                    (0, 192, 0),
                    2,
                )
            else:
                cv2.line(
                    new_frame,
                    (0, int(b)),
                    (width, int(m_plot * width + b)),
                    (0, 0, 255),
                    2,
                )

        new_frame = cv2.resize(new_frame, (width * 2, height * 2))

        cv2.imshow("Pose Detection", new_frame)
    
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break  
    else:
        break

cap.release()
cv2.destroyAllWindows()