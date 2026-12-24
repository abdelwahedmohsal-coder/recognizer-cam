"""Entry point of the AI security camera.

Each loop: read a frame -> YOLO finds people -> draw boxes -> alarm check ->
save to video -> show status -> display. Keys: Q quit, R record, M mute.

Webcam:      python main.py
No webcam:   python main.py --source people.mp4   (or a photo like people.jpg)
"""

import argparse
import logging
import sys
from typing import Optional

# Check the basic packages first, so a missing one gives a friendly message
# instead of a long error.
try:
    import cv2
    import numpy  # noqa: F401  (OpenCV needs it)
except ImportError as exc:
    sys.exit(
        f"Missing Python package '{exc.name}'. "
        "Install everything with: pip install -r requirements.txt"
    )

import config
from ai.motion_detector import MotionDetector, MotionResult
from ai.yolo_detector import DetectorError, YoloDetector
from alerts.alarm_manager import AlarmManager
from camera.camera_manager import CameraError, CameraManager
from camera.video_file_source import VideoFileError, VideoFileSource
from camera.video_source import VideoSource
from recording.video_recorder import RecordingError, VideoRecorder
from utils.drawing import draw_alert_banner, draw_detections, draw_motion, draw_status

logger = logging.getLogger("main")
security_log = logging.getLogger("security")


def configure_logging() -> None:
    """Log to the screen AND to logs/security.log."""
    handlers = [logging.StreamHandler()]
    file_error = None
    try:
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.FileHandler(config.LOGS_DIR / config.LOG_FILE_NAME, encoding="utf-8")
        )
    except OSError as exc:
        file_error = exc  # keep going with screen logging only

    logging.basicConfig(level=config.LOG_LEVEL, format=config.LOG_FORMAT, handlers=handlers)
    if file_error is not None:
        logger.warning("Cannot write the log file, logging to screen only: %s", file_error)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI security camera with YOLO")
    parser.add_argument(
        "--source",
        default=config.SOURCE,
        help="'camera' for the webcam, or the path of a video/photo file",
    )
    return parser.parse_args()


def build_source(source: str) -> VideoSource:
    """Pick the webcam or a file, depending on what the user asked for."""
    if source.lower() == "camera":
        return CameraManager(
            config.CAMERA_INDEX, config.FRAME_WIDTH, config.FRAME_HEIGHT
        )
    return VideoFileSource(source, config.LOOP_VIDEO)


def key_is(key: int, character: str) -> bool:
    """True if the pressed key matches the character (Caps Lock on or off)."""
    return key in (ord(character.lower()), ord(character.upper()))


def window_was_closed() -> bool:
    """True if the user closed the window with the X button."""
    return cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1


def start_recording(recorder: VideoRecorder, frame) -> None:
    """Start recording. A failure is reported but does not stop the camera."""
    height, width = frame.shape[:2]
    try:
        recorder.start((width, height))
    except RecordingError as exc:
        logger.error("Recording not started: %s", exc)


def describe_motion(motion, result) -> str:
    """Short text for the on-screen motion status line."""
    if motion is None:
        return "OFF"
    if motion.is_warming_up:
        return "learning the scene..."
    if result is not None and result.motion_detected:
        return f"YES ({len(result.regions)} moving region(s))"
    return "none"


def run(source_name: str) -> int:
    """Run the security camera. Returns 0 on success, 1 on error."""
    # 1. Check the settings, then build the parts. Each can fail clearly.
    try:
        config.validate()
        detector = YoloDetector(
            config.MODEL_PATH,
            config.CONFIDENCE_THRESHOLD,
            config.TARGET_CLASS_IDS,
        )
    except (config.ConfigError, DetectorError) as exc:
        logger.error("%s", exc)
        return 1

    source = build_source(source_name)
    is_camera = source_name.lower() == "camera"
    recorder = VideoRecorder(
        config.RECORDINGS_DIR,
        config.RECORD_FPS,
        config.RECORD_CODEC,
        config.RECORD_EXTENSION,
        config.MIN_FREE_DISK_MB,
        config.DISK_CHECK_INTERVAL_FRAMES,
    )
    alarm = AlarmManager(
        config.ALARM_COOLDOWN_SECONDS,
        config.ALARM_START_MUTED,
        config.ALARM_FREQUENCY_HZ,
        config.ALARM_BEEP_MS,
        config.ALARM_BEEP_COUNT,
        config.ALERT_HOLD_SECONDS,
    )

    motion = None
    if config.MOTION_ENABLED:
        motion = MotionDetector(
            config.MOTION_SENSITIVITY,
            config.MOTION_PROCESS_WIDTH,
            config.MOTION_WARMUP_FRAMES,
            config.MOTION_CONFIRM_FRAMES,
            config.MOTION_CLEAR_FRAMES,
            config.MOTION_MAX_AREA_PERCENT,
        )
    motion_active = False

    failed_reads = 0
    failed_detections = 0
    first_frame = True

    # 2. Open the source and process frames until the user quits.
    try:
        with source:  # opens now, releases automatically at the end
            security_log.info("Security camera started (source: %s).", source_name)
            logger.info(
                "Running. Q = quit, R = record on/off, M = mute on/off."
            )
            while True:
                frame = source.read_frame()

                if frame is None:
                    if not source.is_opened:  # a video file reached its end
                        break
                    failed_reads += 1
                    if failed_reads >= config.MAX_CONSECUTIVE_READ_FAILURES:
                        logger.error(
                            "The camera was disconnected or stopped sending "
                            "frames (%d failed reads in a row). Stopping.",
                            failed_reads,
                        )
                        return 1
                    continue
                failed_reads = 0

                # Start recording automatically on the first frame.
                if first_frame:
                    first_frame = False
                    if config.AUTO_START_RECORDING:
                        start_recording(recorder, frame)

                # Motion runs on the CLEAN frame, before anything is drawn on
                # it. Otherwise our own boxes would look like movement.
                motion_result: Optional[MotionResult] = None
                if motion is not None:
                    try:
                        motion_result = motion.detect(frame)
                    except cv2.error as exc:
                        # Motion is a helper. If it breaks, turn it off and
                        # keep the camera, YOLO, recording and alarm running.
                        logger.error("Motion detection failed and was turned off: %s", exc)
                        motion = None
                        if motion_active:
                            motion_active = False
                            security_log.info("MOTION stopped (detector turned off).")
                if motion_result is not None and motion_result.motion_detected != motion_active:
                    motion_active = motion_result.motion_detected
                    if motion_active:
                        security_log.info(
                            "MOTION started (%d moving region(s)).",
                            len(motion_result.regions),
                        )
                    else:
                        security_log.info("MOTION stopped.")

                # Detect people. One bad frame is tolerated; several in a
                # row mean something is really wrong.
                try:
                    detections = detector.detect(frame)
                    failed_detections = 0
                except DetectorError as exc:
                    failed_detections += 1
                    logger.error("Detection failed on this frame: %s", exc)
                    if failed_detections >= config.MAX_CONSECUTIVE_DETECTION_FAILURES:
                        logger.error("Detection keeps failing. Stopping.")
                        return 1
                    detections = []

                draw_detections(frame, detections)
                people = sum(1 for d in detections if d.label == "person")

                alarm.update(people)

                # Save the frame (with boxes, without the status text).
                if recorder.is_recording:
                    try:
                        recorder.write(frame)
                    except RecordingError as exc:
                        logger.error("Recording stopped: %s", exc)

                # Everything below is for the screen only.
                height, width = frame.shape[:2]
                camera_text = f"ON {width}x{height}" if is_camera else "test source"
                if motion_result is not None:
                    draw_motion(frame, motion_result.regions)
                draw_status(
                    frame,
                    people,
                    camera_text,
                    recorder.is_recording,
                    alarm.muted,
                    describe_motion(motion, motion_result),
                )
                if alarm.alert_active:
                    draw_alert_banner(frame, config.WARNING_TEXT)

                cv2.imshow(config.WINDOW_NAME, frame)

                # waitKey also lets OpenCV refresh the window.
                key = cv2.waitKey(source.frame_delay_ms) & 0xFF
                if key_is(key, config.QUIT_KEY):
                    logger.info("Quit key pressed.")
                    break
                if key_is(key, config.RECORD_KEY):
                    if recorder.is_recording:
                        recorder.stop()
                    else:
                        start_recording(recorder, frame)
                if key_is(key, config.MUTE_KEY):
                    alarm.toggle_mute()
                if window_was_closed():
                    logger.info("Window closed.")
                    break
    except CameraError as exc:
        logger.error("%s", exc)
        logger.info(
            "No webcam? Test with a video or photo: python main.py --source people.mp4"
        )
        return 1
    except (VideoFileError, DetectorError) as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupted with Ctrl+C.")
    except Exception:
        logger.exception("Unexpected error.")
        return 1
    finally:
        # Runs on every exit path, so the recording is always saved.
        recorder.stop()
        cv2.destroyAllWindows()
        security_log.info("Security camera stopped.")

    logger.info("Shut down cleanly.")
    return 0


if __name__ == "__main__":
    configure_logging()
    sys.exit(run(parse_args().source))
