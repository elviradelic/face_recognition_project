from app.config import INPUT_PATH
from app.video_runner import run_on_video


def main():
    print("=== Face Recognition (CLI) ===")

    result = run_on_video(INPUT_PATH)

    print("\nVideo:", result["video"])
    print("Target:", result["target"])
    print("Processed frames:", result["processed_frames"])
    print("Target found:", result["found"])
    print("Found at second:", result["found_at_second"])
    print("Best distance:", result["best_distance"])
    print("Best match at second:", result["best_at_second"])
    print("Match threshold:", result["match_threshold"])
    confidence = (1 - result["best_distance"]) * 100
    print("Confidence:", round(confidence, 2), "%")


if __name__ == "__main__":
    main()