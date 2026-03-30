from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors
import cv2

model = YOLO("yolov8n.pt")

track_history = {}

def process_frame(frame):
    """Detect cats, draw blue boxes, and track movement"""
    results = model.track(frame, persist=True, classes=[15], verbose=False)

    annotator = Annotator(frame)
    
    cv2.putText(frame, "Pratimakorn-Clicknext-Internship-2024", (frame.shape[1] - 650, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):
            annotator.box_label(box, label=f"cat {track_id}", color=(255, 0, 0))

            cx = int((box[0] + box[2]) / 2)
            cy = int((box[1] + box[3]) / 2)
            
            if track_id not in track_history:
                track_history[track_id] = []
            track_history[track_id].append((cx, cy))
            
            if len(track_history[track_id]) > 30:
                track_history[track_id].pop(0)

            # Draw the line
            points = track_history[track_id]
            for i in range(1, len(points)):
                cv2.line(frame, points[i - 1], points[i], (0, 255, 255), 2)

    return annotator.result()


if __name__ == "__main__":
    video_path = "CatZoomies.mp4"
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        processed_frame = process_frame(frame)
        cv2.imshow("YOLOv8 Cat Tracker", processed_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
