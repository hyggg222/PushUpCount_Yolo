import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO
from scipy.signal import find_peaks
import os

# === CONFIG ===
video_name = 'WIN_20250722_14_00_23_Pro.mp4'
# Use relative paths
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
video_path = os.path.join(base_dir, 'data', video_name)
model_path = 'yolov8s-pose.pt'  # Let YOLO autodownload or find it
output_csv_path = os.path.join(base_dir, 'test_res', 'keypoints_reps.csv')
output_video_dir = os.path.join(base_dir, 'test_res', 'annotated_frames') # Directory to save annotated frames
tracking_point = 6  # left_shoulder = 5, right_shoulder = 6, nose = 0, mid_hip ≈ (11+12)/2

# Ensure output directory exists
os.makedirs(output_video_dir, exist_ok=True)

# === Load model ===
model = YOLO(model_path)
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if not cap.isOpened():
    print(f"Lỗi: Không thể mở video tại {video_path}")
    exit()

# === Đọc và trích keypoint ===
keypoint_traj = []
all_keypoints = []
all_frames = [] # Store all frames to re-process for video output

print("🚀 Bắt đầu trích xuất keypoint và đọc khung hình...")
for frame_idx in tqdm(range(total_frames), desc="Trích keypoint"):
    ret, frame = cap.read()
    if not ret:
        break
    all_frames.append(frame.copy()) # Store a copy of the frame

    results = model(frame, verbose=False) # Set verbose to False to suppress redundant output
    keypoints = results[0].keypoints
    if keypoints is not None and len(keypoints.xy) > 0:
        person = keypoints.xy[0].cpu().numpy()
        all_keypoints.append(person)
        keypoint_traj.append(person[tracking_point][1])  # y-coordinate
    else:
        all_keypoints.append(None)
        keypoint_traj.append(None)

cap.release()
print("✅ Hoàn tất trích xuất keypoint.")

# === Tiền xử lý trajectory ===
keypoint_traj_np = np.array([
    y if y is not None else np.nan
    for y in keypoint_traj
])
keypoint_traj_np = pd.Series(keypoint_traj_np).interpolate(limit_direction='both').fillna(method='bfill').fillna(method='ffill')

# === Phát hiện rep bằng valley và peak ===
# Find peaks in the *negative* trajectory to identify valleys (lowest points)
# A lower y-coordinate means the body part is higher in the frame.
# So, for a downward movement (like a squat), the lowest point of the shoulder (max y-value) is a valley.
# We are looking for peaks in the negative trajectory, which correspond to valleys (max y-values) in the original trajectory.
peaks, _ = find_peaks(-keypoint_traj_np, distance=int(fps*0.5))  # Adjusted distance based on typical rep speed

reps_count = 0
rep_ranges = [] # Store (start_frame, end_frame, rep_number)

# Logic to identify actual reps between two consecutive "lowest points" (peaks in negative traj)
# A full rep typically involves going down and coming back up.
# We consider a rep completed when the tracking point reaches a "valley" (lowest point) and then starts to ascend,
# reaching another "valley" at the end of the rep's downward phase.
if len(peaks) > 1:
    for i in range(len(peaks) - 1):
        start_frame_rep = peaks[i]
        end_frame_rep = peaks[i+1]

        # Ensure all keypoints are available for the entire segment
        segment_keypoints = all_keypoints[start_frame_rep : end_frame_rep]
        if all(k is not None for k in segment_keypoints):
            reps_count += 1
            rep_ranges.append((start_frame_rep, end_frame_rep, reps_count))

print(f"🔁 Số rep phát hiện được: {reps_count}")

# === Ghi CSV ===
csv_rows = []
for idx, (start_frame, end_frame, rep_num) in enumerate(rep_ranges):
    # Iterate through frames within this detected rep
    for f_offset, keypoints_frame in enumerate(all_keypoints[start_frame:end_frame]):
        if keypoints_frame is not None:
            flat_keypoints = keypoints_frame.flatten()
            csv_rows.append({
                'rep': rep_num,
                'frame_in_rep': f_offset, # Frame index relative to the start of the rep
                'absolute_frame': start_frame + f_offset, # Absolute frame index in the video
                **{f'kp_{i}': val for i, val in enumerate(flat_keypoints)}
            })
        else:
            # Handle cases where keypoints might be None in a rep segment (though interpolated earlier, good to be safe)
            csv_rows.append({
                'rep': rep_num,
                'frame_in_rep': f_offset,
                'absolute_frame': start_frame + f_offset,
                **{f'kp_{i}': np.nan for i in range(len(all_keypoints[0].flatten()) if len(all_keypoints) > 0 and all_keypoints[0] is not None else 34)} # Assuming 17 keypoints * 2 coords = 34
            })


df = pd.DataFrame(csv_rows)
df.to_csv(output_csv_path, index=False)
print(f"✅ Lưu keypoints theo rep vào: {output_csv_path}")


## Hiển Thị Rep Trực Tiếp Trên Video Gốc
# === Trực quan hóa và lưu video với chú thích ===
print(f"🎬 Bắt đầu tạo video với chú thích keypoint và số rep...")

# Initialize video writer if you want to create a new video file
# fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4
# out = cv2.VideoWriter(output_video_path, fourcc, fps, (all_frames[0].shape[1], all_frames[0].shape[0]))

for i, frame in enumerate(tqdm(all_frames, desc="Tạo khung hình chú thích")):
    if all_keypoints[i] is not None:
        # Draw keypoints (simplified - for full drawing, use ultralytics's plot_examples)
        for kp in all_keypoints[i]:
            x, y = int(kp[0]), int(kp[1])
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1) # Green circles for keypoints

        # Draw lines connecting keypoints (basic example, can be expanded)
        # For example, connect shoulder to hip
        if tracking_point == 6 and len(all_keypoints[i]) >= 12: # Right shoulder (6) and right hip (12)
             pt1 = (int(all_keypoints[i][6][0]), int(all_keypoints[i][6][1]))
             pt2 = (int(all_keypoints[i][12][0]), int(all_keypoints[i][12][1]))
             cv2.line(frame, pt1, pt2, (255, 0, 0), 2) # Blue line

        # Add the tracking point in a different color
        x_track, y_track = int(all_keypoints[i][tracking_point][0]), int(all_keypoints[i][tracking_point][1])
        cv2.circle(frame, (x_track, y_track), 5, (0, 0, 255), -1) # Red circle for tracking point


    # Determine current rep number for the frame
    current_rep_display = 0
    for start_f, end_f, rep_num in rep_ranges:
        if start_f <= i < end_f:
            current_rep_display = rep_num
            break

    # Display rep count on the frame
    cv2.putText(frame, f"Rep: {current_rep_display}/{reps_count}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

    # Save the annotated frame
    frame_output_path = os.path.join(output_video_dir, f"frame_{i:05d}.jpg")
    cv2.imwrite(frame_output_path, frame)

    # Display frame (optional, for real-time viewing)
    # cv2.imshow("Annotated Video", frame)
    # if cv2.waitKey(1) & 0xFF == ord('q'):
    #     break

# if 'out' in locals() and out.isOpened():
#     out.release()
# cv2.destroyAllWindows() # Close all OpenCV windows

print(f"✅ Đã lưu tất cả các khung hình chú thích vào thư mục: {output_video_dir}")
print("Bạn có thể sử dụng các khung hình này để tạo video mới bằng công cụ bên ngoài (ví dụ: FFmpeg).")
print(f"Lệnh FFmpeg ví dụ: ffmpeg -framerate {fps} -i {output_video_dir}/frame_%05d.jpg -c:v libx264 -pix_fmt yuv420p {output_video_dir}/output_video.mp4")