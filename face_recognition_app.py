import cv2
import face_recognition
import numpy as np
import os

DATASET_DIR = "dataset"
TOLERANCE = 0.5


def load_known_faces(dataset_dir: str) -> tuple[list, list]:
    known_encodings = []
    known_names = []

    if not os.path.exists(dataset_dir):
        print(f"[WARN] Dataset folder '{dataset_dir}' not found. No known faces loaded.")
        return known_encodings, known_names

    for person_name in os.listdir(dataset_dir):
        person_dir = os.path.join(dataset_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        for image_file in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_file)
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)

            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(person_name)
                print(f"[INFO] Loaded face for: {person_name} ({image_file})")
            else:
                print(f"[WARN] No face detected in {image_path}, skipping.")

    print(f"[INFO] Total known faces loaded: {len(known_encodings)}")
    return known_encodings, known_names


def identify_face(face_encoding, known_encodings: list, known_names: list) -> str:
    if not known_encodings:
        return "Unknown"

    distances = face_recognition.face_distance(known_encodings, face_encoding)
    best_match_index = np.argmin(distances)

    if distances[best_match_index] <= TOLERANCE:
        return known_names[best_match_index]

    return "Unknown"


def main():
    print("[INFO] Loading known faces from dataset...")
    known_encodings, known_names = load_known_faces(DATASET_DIR)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Starting webcam stream. Press 'q' to quit.")

    frame_count = 0
    face_locations = []
    face_labels = []

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to capture frame.")
            break

        # Process every 2nd frame for better performance
        if frame_count % 2 == 0:
            # Resize frame to 1/2 for faster face detection
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_labels = [
                identify_face(enc, known_encodings, known_names)
                for enc in face_encodings
            ]

        # Scale face locations back to full frame size
        for (top, right, bottom, left), label in zip(face_locations, face_labels):
            top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2

            color = (0, 255, 0) if label != "Unknown" else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Label background
            cv2.rectangle(frame, (left, bottom - 28), (right, bottom), color, cv2.FILLED)
            cv2.putText(
                frame, label,
                (left + 6, bottom - 8),
                cv2.FONT_HERSHEY_DUPLEX,
                0.65, (255, 255, 255), 1
            )

        cv2.imshow("Face Recognition MVP", frame)

        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quitting.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
