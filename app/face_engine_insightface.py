import os
import cv2
import numpy as np
from insightface.app import FaceAnalysis

from app.config import KNOWN_FACES_DIR, TARGET_NAME

# CPU verzija
_app = FaceAnalysis(name="buffalo_l")
_app.prepare(ctx_id=-1, det_size=(640, 640))


def _norm(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-8)


def load_target_embedding() -> np.ndarray:
    """
    Učita embedding za TARGET_NAME iz foldera:
    known_faces/<TARGET_NAME>/*.jpg|png|jpeg
    Uzima prosjek svih embeddinga.
    """
    if not TARGET_NAME:
        raise RuntimeError("TARGET_NAME nije postavljen u .env (npr. TARGET_NAME=angelina).")

    target_dir = os.path.join(KNOWN_FACES_DIR, TARGET_NAME)
    if not os.path.isdir(target_dir):
        raise RuntimeError(f"Target folder ne postoji: {target_dir}")

    embs = []
    for fn in os.listdir(target_dir):
        if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        path = os.path.join(target_dir, fn)
        img = cv2.imread(path)
        if img is None:
            continue

        faces = _app.get(img)
        if not faces:
            continue

        # Uzmi najveće lice ako ih ima više
        faces = sorted(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            reverse=True
        )

        embs.append(_norm(faces[0].embedding))

    if not embs:
        raise RuntimeError(f"Nema validnih lica u target folderu: {target_dir}")

    mean_emb = _norm(np.mean(np.stack(embs), axis=0))
    return mean_emb


TARGET_EMB = load_target_embedding()


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - float(np.dot(a, b))


def detect_faces_with_distance(bgr_frame: np.ndarray):
    """
    Vrati listu detektovanih lica sa bbox i distancom prema targetu.
    """
    faces = _app.get(bgr_frame)
    out = []

    for f in faces:
        emb = _norm(f.embedding)
        dist = cosine_distance(TARGET_EMB, emb)
        x1, y1, x2, y2 = f.bbox.astype(int)

        out.append({
            "bbox": (x1, y1, x2, y2),
            "distance": dist
        })

    return out