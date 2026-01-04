import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO
from scipy.signal import find_peaks
import os

video_name = 'test_video.mp4'
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video_path = os.path.join(base_dir, 'data', video_name)
model_path = 'yolov8s-pose.pt'
output_csv_path = os.path.join(base_dir, 'test_res', 'keypoints_reps.csv')
output_video_dir = os.path.join(base_dir, 'test_res', 'annotated_frames')
tracking_point = 6

os.makedirs(output_video_dir, exist_ok=True)

model = YOLO(model_path)
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if not cap.isOpened():
    exit()

keypoint_traj = []
all_keypoints = []
all_frames = []

for frame_idx in tqdm(range(total_frames)):
    ret, frame = cap.read()
    if not ret:
        break
    all_frames.append(frame.copy())

    results = model(frame, verbose=False)
    keypoints = results[0].keypoints
    if keypoints is not None and len(keypoints.xy) > 0:
        person = keypoints.xy[0].cpu().numpy()
        all_keypoints.append(person)
        keypoint_traj.append(person[tracking_point][1])
    else:
        all_keypoints.append(None)
        keypoint_traj.append(None)

cap.release()

keypoint_traj_np = np.array([
    y if y is not None else np.nan
    for y in keypoint_traj
])
keypoint_traj_np = pd.Series(keypoint_traj_np).interpolate(limit_direction='both').fillna(method='bfill').fillna(method='ffill')

peaks, _ = find_peaks(-keypoint_traj_np, distance=int(fps*0.5))

reps_count = 0
rep_ranges = []

if len(peaks) > 1:
    for i in range(len(peaks) - 1):
        start_frame_rep = peaks[i]
        end_frame_rep = peaks[i+1]

        segment_keypoints = all_keypoints[start_frame_rep : end_frame_rep]
        if all(k is not None for k in segment_keypoints):
            reps_count += 1
            rep_ranges.append((start_frame_rep, end_frame_rep, reps_count))

csv_rows = []
for idx, (start_frame, end_frame, rep_num) in enumerate(rep_ranges):
    for f_offset, keypoints_frame in enumerate(all_keypoints[start_frame:end_frame]):
        if keypoints_frame is not None:
            flat_keypoints = keypoints_frame.flatten()
            csv_rows.append({
                'rep': rep_num,
                'frame_in_rep': f_offset,
                'absolute_frame': start_frame + f_offset,
                **{f'kp_{i}': val for i, val in enumerate(flat_keypoints)}
            })
        else:
            csv_rows.append({
                'rep': rep_num,
                'frame_in_rep': f_offset,
                'absolute_frame': start_frame + f_offset,
                **{f'kp_{i}': np.nan for i in range(len(all_keypoints[0].flatten()) if len(all_keypoints) > 0 and all_keypoints[0] is not None else 34)}
            })

df = pd.DataFrame(csv_rows)
df.to_csv(output_csv_path, index=False)

for i, frame in enumerate(tqdm(all_frames)):
    if all_keypoints[i] is not None:
        for kp in all_keypoints[i]:
            x, y = int(kp[0]), int(kp[1])
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

        if tracking_point == 6 and len(all_keypoints[i]) >= 12:
             pt1 = (int(all_keypoints[i][6][0]), int(all_keypoints[i][6][1]))
             pt2 = (int(all_keypoints[i][12][0]), int(all_keypoints[i][12][1]))
             cv2.line(frame, pt1, pt2, (255, 0, 0), 2)

        x_track, y_track = int(all_keypoints[i][tracking_point][0]), int(all_keypoints[i][tracking_point][1])
        cv2.circle(frame, (x_track, y_track), 5, (0, 0, 255), -1)

    current_rep_display = 0
    for start_f, end_f, rep_num in rep_ranges:
        if start_f <= i < end_f:
            current_rep_display = rep_num
            break

    cv2.putText(frame, f"Rep: {current_rep_display}/{reps_count}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

    frame_output_path = os.path.join(output_video_dir, f"frame_{i:05d}.jpg")
    cv2.imwrite(frame_output_path, frame)