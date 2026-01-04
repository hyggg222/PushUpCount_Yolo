import cv2
from ultralytics import YOLO
import numpy as np
import os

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

video_name = "test_video.mp4"
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
test_res_dir = os.path.join(base_dir, "test_res")
input_video_path = os.path.join(data_dir, video_name)

cap = cv2.VideoCapture(input_video_path)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

print(f"Video size: {frame_width}x{frame_height}, FPS: {fps}")
if fps == 0:
    fps = 30

if not os.path.exists(test_res_dir):
    os.makedirs(test_res_dir)
output_video_path = os.path.join(test_res_dir, f"output_{video_name}")
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

print("Video capture is opened.")

while cap.isOpened():
    success, frame = cap.read()

    if success:
        pose_results = pose_model(frame, verbose=False, conf=0.5)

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

            pose_annotated_frame = person.plot()
            pose_annotated_frame = np.array(pose_annotated_frame)
            pose_annotated_frame = pose_annotated_frame[..., :3].astype(np.uint8)

            if pose_annotated_frame.shape[2] == 3:
                out.write(pose_annotated_frame)
            else:
                pass

            cv2.imshow("Pose Detection", pose_annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break
    
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Processed video saved to: {output_video_path}")