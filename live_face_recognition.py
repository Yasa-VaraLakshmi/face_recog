import argparse
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np

DATASET_DIR = Path("dataset")
FACE_SIZE = (200, 200)
DEFAULT_THRESHOLD = 55.0
SMOOTHING_WINDOW = 7


def preprocess_face(gray_face: np.ndarray) -> np.ndarray:
    resized = cv2.resize(gray_face, FACE_SIZE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    return cv2.GaussianBlur(enhanced, (3, 3), 0)


def detect_largest_face(gray: np.ndarray, detector: cv2.CascadeClassifier):
    detections = detector.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=6,
        minSize=(90, 90),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(detections) == 0:
        return None
    return max(detections, key=lambda r: r[2] * r[3])


def build_training_data(dataset_dir: Path, detector: cv2.CascadeClassifier):
    faces = []
    labels = []
    label_to_name = {}
    per_person_count = {}

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_dir.resolve()}")

    person_dirs = sorted([p for p in dataset_dir.iterdir() if p.is_dir()])
    if not person_dirs:
        raise RuntimeError("No person folders found inside dataset.")

    next_label = 0
    for person_dir in person_dirs:
        image_files = sorted(
            [p for p in person_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        )
        if not image_files:
            continue

        current_faces = []
        for image_path in image_files:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            face_rect = detect_largest_face(image, detector)
            if face_rect is None:
                continue

            x, y, w, h = face_rect
            crop = image[y : y + h, x : x + w]
            processed = preprocess_face(crop)
            current_faces.append(processed)
            current_faces.append(cv2.flip(processed, 1))

        if not current_faces:
            continue

        label_to_name[next_label] = person_dir.name
        per_person_count[person_dir.name] = len(current_faces)

        for face in current_faces:
            faces.append(face)
            labels.append(next_label)

        next_label += 1

    if not faces:
        raise RuntimeError("No usable face images found. Capture clearer face-only images first.")

    return faces, np.array(labels, dtype=np.int32), label_to_name, per_person_count


def most_stable_name(history: deque):
    if not history:
        return "Unknown", None
    names = [item[0] for item in history if item[0] != "Unknown"]
    if not names:
        return "Unknown", None
    winner, count = Counter(names).most_common(1)[0]
    confidences = [conf for name, conf in history if name == winner and conf is not None]
    avg_conf = float(np.mean(confidences)) if confidences else None
    if count < max(2, len(history) // 2):
        return "Unknown", avg_conf
    return winner, avg_conf


def main():
    parser = argparse.ArgumentParser(description="Live face recognition with OpenCV LBPH")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="LBPH confidence threshold (lower = stricter, default: 55)",
    )
    args = parser.parse_args()

    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError("Install dependency: pip install opencv-contrib-python numpy")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("Failed to load Haar cascade.")

    faces, labels, label_map, counts = build_training_data(DATASET_DIR, detector)

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=2, neighbors=16, grid_x=8, grid_y=8)
    recognizer.train(faces, labels)

    print("Training complete:")
    for name, count in counts.items():
        print(f"  {name}: {count} samples")

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open webcam (camera index {args.camera}).")

    history = deque(maxlen=SMOOTHING_WINDOW)
    print("Live recognition started. Press 'q' to quit.")

    while True:
        ok, frame = camera.read()
        if not ok:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rect = detect_largest_face(gray, detector)

        display_name = "Unknown"
        display_conf = None

        if rect is not None:
            x, y, w, h = rect
            face_roi = gray[y : y + h, x : x + w]
            processed = preprocess_face(face_roi)

            predicted_label, confidence = recognizer.predict(processed)
            if confidence <= args.threshold and predicted_label in label_map:
                current_name = label_map[predicted_label]
                history.append((current_name, confidence))
            else:
                history.append(("Unknown", confidence))

            display_name, display_conf = most_stable_name(history)
            color = (0, 255, 0) if display_name != "Unknown" else (0, 0, 255)
            text_conf = f"{display_conf:.1f}" if display_conf is not None else "-"
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"{display_name} ({text_conf})",
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )
        else:
            history.append(("Unknown", None))

        cv2.imshow("Face Recognition", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
