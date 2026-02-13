import argparse
import time
from pathlib import Path

import cv2
import numpy as np

DATASET_DIR = Path("dataset")
FACE_SIZE = (200, 200)


def next_image_index(person_dir: Path) -> int:
    max_index = -1
    for img in person_dir.glob("image_*.png"):
        suffix = img.stem.replace("image_", "")
        if suffix.isdigit():
            max_index = max(max_index, int(suffix))
    return max_index + 1


def preprocess_face(gray_face: np.ndarray) -> np.ndarray:
    resized = cv2.resize(gray_face, FACE_SIZE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    return cv2.GaussianBlur(enhanced, (3, 3), 0)


def face_is_blurry(face: np.ndarray, threshold: float = 90.0) -> bool:
    return cv2.Laplacian(face, cv2.CV_64F).var() < threshold


def parse_args():
    parser = argparse.ArgumentParser(description="Capture high-quality face images into dataset/<name>/")
    parser.add_argument("--name", required=True, help="Person name (folder name under dataset)")
    parser.add_argument("--count", type=int, default=80, help="Number of images to save (default: 80)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--delay", type=float, default=0.2, help="Seconds between saved images (default: 0.2)")
    return parser.parse_args()


def main():
    args = parse_args()
    name = args.name.strip()
    if not name:
        raise ValueError("--name cannot be empty")

    person_dir = DATASET_DIR / name
    person_dir.mkdir(parents=True, exist_ok=True)

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("Failed to load Haar cascade.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam (camera index {args.camera}).")

    image_idx = next_image_index(person_dir)
    saved = 0
    last_saved_time = 0.0
    previous_face = None

    print(f"Capturing for '{name}' into {person_dir.resolve()}")
    print("Move slightly (left/right/up/down), change expression, and keep face in frame.")
    print("Press 'q' to stop early.")

    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=6,
            minSize=(90, 90),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        status_text = "No face"
        status_color = (0, 0, 255)

        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            crop = gray[y : y + h, x : x + w]
            processed = preprocess_face(crop)

            blurry = face_is_blurry(processed)
            diverse_enough = True
            if previous_face is not None:
                diff = cv2.absdiff(previous_face, processed)
                diverse_enough = float(np.mean(diff)) > 2.8

            if blurry:
                status_text = "Blurry - hold still"
                status_color = (0, 165, 255)
            elif not diverse_enough:
                status_text = "Move slightly"
                status_color = (0, 165, 255)
            else:
                now = time.monotonic()
                if now - last_saved_time >= args.delay:
                    out_path = person_dir / f"image_{image_idx}.png"
                    cv2.imwrite(str(out_path), processed)
                    image_idx += 1
                    saved += 1
                    last_saved_time = now
                    previous_face = processed

                status_text = "Saved"
                status_color = (0, 255, 0)

            cv2.rectangle(frame, (x, y), (x + w, y + h), status_color, 2)

        cv2.putText(frame, f"{name}: {saved}/{args.count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, status_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.imshow("Capture Faces", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images for '{name}'.")


if __name__ == "__main__":
    main()
