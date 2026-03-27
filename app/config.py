import os
from dotenv import load_dotenv

load_dotenv()

KNOWN_FACES_DIR = os.getenv("KNOWN_FACES_DIR", "known_faces")
TARGET_NAME = os.getenv("TARGET_NAME", "").strip()

INPUT_MODE = os.getenv("INPUT_MODE", "video")
INPUT_PATH = os.getenv("INPUT_PATH", "")

FRAME_EVERY = int(os.getenv("FRAME_EVERY", "2"))
MAX_FRAMES = int(os.getenv("MAX_FRAMES", "0"))

MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.35"))

OUTPUT_JSON = os.getenv("OUTPUT_JSON", "")
SHOW_WINDOW = os.getenv("SHOW_WINDOW", "true").lower() in ("1", "true", "yes", "y")