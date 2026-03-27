import cv2
import json

from app.config import FRAME_EVERY, MAX_FRAMES, OUTPUT_JSON, MATCH_THRESHOLD, SHOW_WINDOW, TARGET_NAME
from app.face_engine_insightface import detect_faces_with_distance


def run_on_video(video_path: str):
    print("VIDEO PATH:", video_path)

    cap = cv2.VideoCapture(video_path)
    print("Opened:", cap.isOpened())

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    processed = 0
    frame_idx = 0

    best = {"distance": 999.0, "second": None}
    found = False
    found_at = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1

        if FRAME_EVERY > 1 and (frame_idx % FRAME_EVERY != 0):
            continue

        detections = detect_faces_with_distance(frame)

        for d in detections:
            dist = d["distance"]

            if dist < best["distance"]:
                best = {"distance": round(dist, 3), "second": round(frame_idx / fps, 2)}

            if dist <= MATCH_THRESHOLD:
                found = True
                if found_at is None:
                    found_at = round(frame_idx / fps, 2)

            if SHOW_WINDOW:
                x1, y1, x2, y2 = d["bbox"]
                label = f"{TARGET_NAME} dist={dist:.3f}"
                color = (0, 255, 0) if dist <= MATCH_THRESHOLD else (0, 0, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        if SHOW_WINDOW:
            cv2.imshow("Video", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        processed += 1
        if MAX_FRAMES and processed >= MAX_FRAMES:
            break

    cap.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    out = {
        "video": video_path,
        "target": TARGET_NAME,
        "processed_frames": processed,
        "found": found,
        "found_at_second": found_at,
        "best_distance": best["distance"],
        "best_at_second": best["second"],
        "match_threshold": MATCH_THRESHOLD
    }

    if OUTPUT_JSON:
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    return out