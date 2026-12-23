from dataclasses import dataclass
import cv2
from ultralytics import YOLO

#from pose_recognition.classifier import PoseClassifier
from pose_recognition.config import CAMERA_INDEX, CONF_THRESHOLD, YOLO_MODEL_PATH, RF_ARTIFACT_PATH
# pose_recognition.features import extract_features


@dataclass
class FrameResult:
    label: str = "neutral"
    confidence: float = 0.0
    keypoints_xy = None


@dataclass
class LoopState:
    running: bool = True
    debug: bool = True


def event_handler(state: LoopState, wait_ms: int = 1) -> None:
    """Obsługuje klawisze z okna OpenCV i aktualizuje stan pętli."""
    key = cv2.waitKey(wait_ms) & 0xFF
    if key == 255:  # brak wciśniętego klawisza
        return

    if key == ord("q"):
        state.running = False
    elif key == ord("d"):
        state.debug = not state.debug
        print(f"Debug mode: {'ON' if state.debug else 'OFF'}")


'''def recognize_pose(frame, yolo_model: YOLO, clf: PoseClassifier) -> FrameResult:
    results = yolo_model(frame, conf=CONF_THRESHOLD, verbose=False)
    r = results[0]
    if r.boxes is None or len(r.boxes.conf) == 0 or r.keypoints is None:
        return FrameResult()

    best_idx = int(r.boxes.conf.argmax().item())
    kpts_xy = r.keypoints.xy[best_idx].cpu().numpy()
    features = extract_features(kpts_xy)
    label, confidence = clf.predict(features)
    return FrameResult(label=label, confidence=confidence, keypoints_xy=kpts_xy)'''


def draw_result(frame, result: FrameResult, debug: bool):
    canvas = frame.copy()
    text = f"{result.label} ({result.confidence:.2f})"
    cv2.putText(canvas, text, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    if debug:
        cv2.putText(canvas, "DEBUG", (24, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if result.keypoints_xy is not None:
            for x, y in result.keypoints_xy:
                cv2.circle(canvas, (int(x), int(y)), 3, (255, 255, 0), -1)

    return canvas


def render(window_name: str, frame) -> None:
    cv2.imshow(window_name, frame)


def main() -> None:
    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    #clf = PoseClassifier(str(RF_ARTIFACT_PATH))
    cap = cv2.VideoCapture(CAMERA_INDEX)
    window_name = "Live Pose Recognition"
    state = LoopState(running=True, debug=False)

    try:
        while state.running and cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            #result = recognize_pose(frame, yolo_model, clf)
            result = FrameResult()
            canvas = draw_result(frame, result, debug=state.debug)
            render(window_name, canvas)
            event_handler(state, wait_ms=1)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()