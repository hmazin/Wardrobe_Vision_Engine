"""
Abstract base class for all real-time webcam detection scripts.

Concrete detectors inherit from BaseDetector and override:
  - load_model()   – load the AI model(s) from environment / defaults
  - process_frame(frame) → annotated_frame  – inference + overlay
  - window_title() → str  – window caption

Everything else (camera open/close, recording, signal handling, the main loop,
quit-key, overlay quit-text) is handled here once rather than copy-pasted into
every detect_*.py script.

Environment variables read by BaseDetector:
  CAMERA_INDEX      (int, default 0)
  VIDEO_WIDTH       (int, default 1280)
  VIDEO_HEIGHT      (int, default 720)
  VIDEO_FPS         (int, default 30)
  RECORD_VIDEO      "1" to enable recording
  RECORD_VIDEO_PATH path for recording output (default output.mp4)
"""
from __future__ import annotations

import os
import signal
import sys
from abc import ABC, abstractmethod

import cv2
import numpy as np


class BaseDetector(ABC):
    """Abstract real-time detector."""

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def load_model(self) -> None:
        """Load model(s).  Called once in run() before the loop starts."""

    @abstractmethod
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Run inference on *frame* and return the annotated output frame.
        The returned frame should already have all boxes / masks / labels drawn.
        """

    def window_title(self) -> str:
        """Return the OpenCV window caption."""
        return self.__class__.__name__

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Open the camera, run the detection loop, clean up on exit."""
        self._read_env()
        self.load_model()
        self._open_camera()
        self._setup_writer()
        self._install_signal_handlers()

        try:
            self._loop()
        except KeyboardInterrupt:
            print("\nInterrupted.")
        except Exception as exc:  # noqa: BLE001
            print(f"\nError: {exc}")
        finally:
            self._cleanup()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_env(self) -> None:
        self.camera_index = int(os.environ.get("CAMERA_INDEX", "0"))
        self.video_width  = int(os.environ.get("VIDEO_WIDTH",  "1280"))
        self.video_height = int(os.environ.get("VIDEO_HEIGHT", "720"))
        self.video_fps    = int(os.environ.get("VIDEO_FPS",    "30"))
        self.record_video = os.environ.get("RECORD_VIDEO", "0") == "1"
        self.video_path   = os.environ.get("RECORD_VIDEO_PATH", "output.mp4")

    def _open_camera(self) -> None:
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            print(f"Error: cannot open camera at index {self.camera_index}")
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.video_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.video_height)
        self.cap.set(cv2.CAP_PROP_FPS,          self.video_fps)
        print(
            f"Camera {self.camera_index}: "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ "
            f"{int(self.cap.get(cv2.CAP_PROP_FPS))}fps"
        )

    def _setup_writer(self) -> None:
        self.writer = None
        if not self.record_video:
            return
        width, height, fps = self.video_width, self.video_height, self.video_fps
        for codec_name, fourcc in [
            ("H264", cv2.VideoWriter_fourcc(*"H264")),
            ("avc1", cv2.VideoWriter_fourcc(*"avc1")),
            ("X264", cv2.VideoWriter_fourcc(*"X264")),
            ("mp4v", cv2.VideoWriter_fourcc(*"mp4v")),
            ("MJPG", cv2.VideoWriter_fourcc(*"MJPG")),
        ]:
            self.writer = cv2.VideoWriter(
                self.video_path, fourcc, fps, (width, height)
            )
            if self.writer.isOpened():
                print(
                    f"Recording → {self.video_path} "
                    f"({codec_name}, {width}x{height} @ {fps}fps)"
                )
                return
            self.writer.release()
            self.writer = None
        print("Warning: could not initialise video writer — recording disabled.")
        self.record_video = False

    def _install_signal_handlers(self) -> None:
        def _handler(sig, frame):  # noqa: ARG001
            self._cleanup()
            sys.exit(0)

        signal.signal(signal.SIGINT,  _handler)
        signal.signal(signal.SIGTERM, _handler)

    def _loop(self) -> None:
        w, h = self.video_width, self.video_height
        title = self.window_title()
        if self.record_video:
            title += " [RECORDING]"

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: failed to read frame.")
                break

            out = self.process_frame(frame)

            if self.writer is not None and self.writer.isOpened():
                resized = cv2.resize(out, (w, h)) if out.shape[:2] != (h, w) else out
                self.writer.write(resized)

            cv2.putText(
                out, "Press 'q' to quit",
                (10, out.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.imshow(title, out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    def _cleanup(self) -> None:
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()
        if self.writer is not None:
            self.writer.release()
            if self.record_video and os.path.exists(self.video_path):
                size_mb = os.path.getsize(self.video_path) / (1024 * 1024)
                if size_mb > 0:
                    print(f"\nRecording saved: {self.video_path} ({size_mb:.2f} MB)")
                else:
                    print(f"\nWarning: recording file is empty: {self.video_path}")
                    try:
                        os.remove(self.video_path)
                    except OSError:
                        pass
        cv2.destroyAllWindows()
