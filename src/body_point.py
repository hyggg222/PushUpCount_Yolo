import cv2
from ultralytics import YOLO
import numpy as np

# Load Model
pose_model = YOLO("yolov8s-pose.pt")

# Keypoint names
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

# Video
# Video
video_name = "WIN_20250722_14_00_23_Pro.mp4"
# Use relative path assuming script is run from project root or src
import os
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
test_res_dir = os.path.join(base_dir, "test_res")
input_video_path = os.path.join(data_dir, video_name)

# Open the video file
cap = cv2.VideoCapture(input_video_path)

# Get video properties for the output video
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Video size: {frame_width}x{frame_height}, FPS: {fps}")
if fps == 0:
    print("⚠️ FPS là 0, chỉnh lại thành 30.")
    fps = 30

# Define the codec and create VideoWriter object
if not os.path.exists(test_res_dir):
    os.makedirs(test_res_dir)
output_video_path = os.path.join(test_res_dir, f"output_{video_name}") # Name for the output video
fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 format
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

print("Video capture is opened.")

while cap.isOpened():
    success, frame = cap.read()

    if success:
        # Pose detection
        pose_results = pose_model(frame, verbose=False, conf=0.5)

        # Print each body coordinate as a dictionary
        for person in pose_results:
            keypoints = person.keypoints.data[0]
            for keypoint, name in zip(keypoints, keypoint_names):
                x, y, probability = keypoint
                print(
                    {
                        "keypoint": name,
                        "x": x.item(),
                        "y": y.item(),
                        "probability": probability.item(),
                    }
                )

            # Draw annotations on the frame
            pose_annotated_frame = person.plot()
            pose_annotated_frame = np.array(pose_annotated_frame)  # Đảm bảo là numpy
            pose_annotated_frame = pose_annotated_frame[..., :3].astype(np.uint8)  # Cắt kênh alpha nếu có

            if pose_annotated_frame.shape[2] == 3:  # Phải là ảnh BGR 3 kênh
                out.write(pose_annotated_frame)
            else:
                print("⚠️ Frame không hợp lệ, bỏ qua")

            # Display the annotated frame (optional)
            cv2.imshow("Pose Detection", pose_annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # Break the loop if the video has ended
        break
    
# Release everything when the job is finished
cap.release()
out.release() # Release the video writer
cv2.destroyAllWindows()

fourcc = cv2.VideoWriter_fourcc(*'XVID')
output_video_path = output_video_path.replace(".mp4", ".avi")
print(f"Processed video saved to: {output_video_path}")