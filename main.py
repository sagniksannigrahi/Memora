import cv2
from interface.overlay import draw_status, draw_detections
from interface.voice import speak
from vision.object_detector import ObjectDetector
from brain.context_engine import ContextEngine
from vision.face_recognition import FaceRecognizer


def main():
    cap = cv2.VideoCapture(0)  # open webcam

    if not cap.isOpened():
        print("Camera not detected")
        return

    # 🧠 Create AI modules
    detector = ObjectDetector()
    brain = ContextEngine()
    recognizer = FaceRecognizer()   # 👈 NEW

    # 🗣️ Memora greets the user
    speak("Memora assistant started. I am here with you.")

    print("Memora started... Press Q to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Mirror view
        frame = cv2.flip(frame, 1)

        # 👤 Face recognition (runs first)
        recognizer.process(frame)

        # 🧠 Detect objects
        detections = detector.detect(frame)

        # 🧠 Understand context
        brain.process(detections)

        # 🎯 Draw boxes
        frame = draw_detections(frame, detections)

        # UI text
        frame = draw_status(frame, "Memora is watching...")

        # show window
        cv2.imshow("MEMORA - Cognitive Assistant", frame)

        # exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
