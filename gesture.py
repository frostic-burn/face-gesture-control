"""
Subway Surfers Automation System
Real-time CV-based game automation via ADB
"""

import cv2
import numpy as np
import mss
import subprocess
import time
import threading
from queue import Queue, Empty
from dataclasses import dataclass
from typing import Tuple, Optional, List
from collections import deque
import pygetwindow as gw


@dataclass
class GameState:
    lane: int = 1
    is_jumping: bool = False
    is_rolling: bool = False
    last_action_time: float = 0
    obstacle_history: deque = None

    def __post_init__(self):
        if self.obstacle_history is None:
            self.obstacle_history = deque(maxlen=10)


class FrameCapture:
    def __init__(self, window_title: str = "scrcpy"):
        self.window_title = window_title
        self.sct = mss.mss()
        self.window = None
        self.frame_queue = Queue(maxsize=2)
        self.running = False
        self.fps = 0

    def find_window(self) -> bool:
        try:
            windows = gw.getWindowsWithTitle(self.window_title)
            if windows:
                self.window = windows[0]
                return True
        except Exception as e:
            print(f"Window search error: {e}")
        return False

    def get_window_region(self) -> dict:
        if not self.window:
            return None

        return {
            "top": self.window.top,
            "left": self.window.left,
            "width": self.window.width,
            "height": self.window.height
        }

    def capture_loop(self):
        frame_times = deque(maxlen=30)

        while self.running:
            start_time = time.time()

            region = self.get_window_region()
            if not region:
                time.sleep(0.1)
                continue

            screenshot = self.sct.grab(region)
            frame = np.array(screenshot)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            if self.frame_queue.full():
                try:
                    self.frame_queue.get_nowait()
                except Empty:
                    pass

            self.frame_queue.put(frame)

            frame_times.append(time.time() - start_time)
            self.fps = len(frame_times) / sum(frame_times) if frame_times else 0

    def start(self):
        if not self.find_window():
            raise Exception(f"Window '{self.window_title}' not found")

        self.running = True
        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()
        print(f"✓ Frame capture started on window: {self.window_title}")

    def stop(self):
        self.running = False
        if hasattr(self, 'thread'):
            self.thread.join(timeout=2)

    def get_frame(self) -> Optional[np.ndarray]:
        try:
            return self.frame_queue.get_nowait()
        except Empty:
            return None


class ObstacleDetector:
    def __init__(self, use_yolo: bool = False):
        self.use_yolo = use_yolo
        self.model = None

        if use_yolo:
            try:
                from ultralytics import YOLO
                self.model = YOLO('yolov8n.pt')
                print("✓ YOLOv8 model loaded")
            except Exception as e:
                print(f"⚠ YOLO loading failed: {e}")
                print("  Falling back to classic CV")
                self.use_yolo = False

    def detect_obstacles_classic(self, frame: np.ndarray) -> List[dict]:
        h, w = frame.shape[:2]

        roi_top = int(h * 0.2)
        roi_bottom = int(h * 0.8)
        roi = frame[roi_top:roi_bottom, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        obstacles = []

        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 80])
        mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)

        lower_barrier = np.array([10, 50, 50])
        upper_barrier = np.array([25, 255, 255])
        mask_barrier = cv2.inRange(hsv, lower_barrier, upper_barrier)

        combined_mask = cv2.bitwise_or(mask_dark, mask_barrier)

        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 1000:
                continue

            x, y, w_box, h_box = cv2.boundingRect(contour)

            center_x = x + w_box // 2
            lane = int((center_x / w) * 3)
            lane = max(0, min(2, lane))

            distance = 1.0 - (y / roi.shape[0])

            obstacles.append({
                'type': 'obstacle',
                'lane': lane,
                'distance': distance,
                'bbox': (x, y + roi_top, w_box, h_box),
                'area': area
            })

        return obstacles

    def detect_obstacles_yolo(self, frame: np.ndarray) -> List[dict]:
        if not self.model:
            return []

        results = self.model(frame, conf=0.4, verbose=False)

        obstacles = []
        h, w = frame.shape[:2]

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())

                center_x = (x1 + x2) / 2
                lane = int((center_x / w) * 3)
                lane = max(0, min(2, lane))

                distance = 1.0 - (y1 / h)

                obstacles.append({
                    'type': 'obstacle',
                    'lane': lane,
                    'distance': distance,
                    'bbox': (int(x1), int(y1), int(x2-x1), int(y2-y1)),
                    'confidence': float(conf)
                })

        return obstacles

    def detect(self, frame: np.ndarray) -> List[dict]:
        if self.use_yolo and self.model:
            return self.detect_obstacles_yolo(frame)
        else:
            return self.detect_obstacles_classic(frame)


class ADBController:
    def __init__(self, device_id: Optional[str] = None):
        self.device_id = device_id
        self.command_queue = Queue()
        self.running = False
        self.cooldown = 0.15
        self.last_command_time = 0

        self.screen_width = 1080
        self.screen_height = 2400

    def check_connection(self) -> bool:
        try:
            result = subprocess.run(['adb', 'devices'],
                                  capture_output=True, text=True)
            return 'device' in result.stdout
        except FileNotFoundError:
            print("✗ ADB not found. Install Android SDK Platform Tools")
            return False

    def swipe_up(self, duration: int = 100):
        mid_x = self.screen_width // 2
        start_y = int(self.screen_height * 0.7)
        end_y = int(self.screen_height * 0.3)
        self._swipe(mid_x, start_y, mid_x, end_y, duration)

    def swipe_down(self, duration: int = 100):
        mid_x = self.screen_width // 2
        start_y = int(self.screen_height * 0.3)
        end_y = int(self.screen_height * 0.7)
        self._swipe(mid_x, start_y, mid_x, end_y, duration)

    def swipe_left(self, duration: int = 100):
        mid_y = self.screen_height // 2
        start_x = int(self.screen_width * 0.6)
        end_x = int(self.screen_width * 0.2)
        self._swipe(start_x, mid_y, end_x, mid_y, duration)

    def swipe_right(self, duration: int = 100):
        mid_y = self.screen_height // 2
        start_x = int(self.screen_width * 0.4)
        end_x = int(self.screen_width * 0.8)
        self._swipe(start_x, mid_y, end_x, mid_y, duration)

    def _swipe(self, x1: int, y1: int, x2: int, y2: int, duration: int):
        current_time = time.time()
        if current_time - self.last_command_time < self.cooldown:
            return

        cmd = ['adb']
        if self.device_id:
            cmd.extend(['-s', self.device_id])
        cmd.extend(['shell', 'input', 'swipe',
                    str(x1), str(y1), str(x2), str(y2), str(duration)])

        try:
            subprocess.run(cmd, capture_output=True, timeout=1)
            self.last_command_time = current_time
        except subprocess.TimeoutExpired:
            print("⚠ ADB command timeout")


class DecisionEngine:
    def __init__(self, adb_controller: ADBController):
        self.adb = adb_controller
        self.state = GameState()
        self.reaction_distance = 0.6

    def decide_action(self, obstacles: List[dict]):
        current_time = time.time()

        threats = [obs for obs in obstacles
                   if obs['lane'] == self.state.lane
                   and obs['distance'] > self.reaction_distance]

        if not threats:
            return

        closest = min(threats, key=lambda x: x['distance'])

        if current_time - self.state.last_action_time < 0.3:
            return

        if closest['distance'] > 0.8:
            self.adb.swipe_up(duration=80)
            self.state.last_action_time = current_time
            print(f"🎮 JUMP (distance: {closest['distance']:.2f})")

        elif closest['distance'] > 0.6:
            available_lanes = self._get_safe_lanes(obstacles)

            if self.state.lane == 1:
                if 0 in available_lanes:
                    self.adb.swipe_left()
                    self.state.lane = 0
                    print("🎮 MOVE LEFT")
                elif 2 in available_lanes:
                    self.adb.swipe_right()
                    self.state.lane = 2
                    print("🎮 MOVE RIGHT")
                else:
                    self.adb.swipe_up()
                    print("🎮 JUMP (no safe lane)")

            elif self.state.lane == 0:
                if 1 in available_lanes:
                    self.adb.swipe_right()
                    self.state.lane = 1
                    print("🎮 MOVE CENTER")
                else:
                    self.adb.swipe_up()
                    print("🎮 JUMP")

            else:
                if 1 in available_lanes:
                    self.adb.swipe_left()
                    self.state.lane = 1
                    print("🎮 MOVE CENTER")
                else:
                    self.adb.swipe_up()
                    print("🎮 JUMP")

            self.state.last_action_time = current_time

    def _get_safe_lanes(self, obstacles: List[dict]) -> List[int]:
        dangerous_lanes = set()
        for obs in obstacles:
            if obs['distance'] > 0.5:
                dangerous_lanes.add(obs['lane'])

        return [lane for lane in [0, 1, 2] if lane not in dangerous_lanes]


class AutomationSystem:
    def __init__(self, window_title: str = "scrcpy", use_yolo: bool = False):
        self.frame_capture = FrameCapture(window_title)
        self.detector = ObstacleDetector(use_yolo)
        self.adb = ADBController()
        self.decision_engine = DecisionEngine(self.adb)
        self.running = False

        self.frame_count = 0
        self.detection_times = deque(maxlen=30)

    def initialize(self) -> bool:
        print("🚀 Initializing Subway Surfers Automation System...")

        if not self.adb.check_connection():
            return False
        print("✓ ADB connection verified")

        try:
            self.frame_capture.start()
        except Exception as e:
            print(f"✗ Frame capture failed: {e}")
            return False

        time.sleep(0.5)

        test_frame = self.frame_capture.get_frame()
        if test_frame is None:
            print("✗ No frames captured")
            return False

        print(f"✓ Capturing at {test_frame.shape[1]}x{test_frame.shape[0]}")
        print("✓ System ready")
        return True

    def run(self):
        self.running = True
        print("\n▶ Automation started. Press Ctrl+C to stop.\n")

        try:
            while self.running:
                loop_start = time.time()

                frame = self.frame_capture.get_frame()
                if frame is None:
                    time.sleep(0.01)
                    continue

                detect_start = time.time()
                obstacles = self.detector.detect(frame)
                detect_time = time.time() - detect_start
                self.detection_times.append(detect_time)

                self.decision_engine.decide_action(obstacles)

                self._visualize(frame, obstacles)

                self.frame_count += 1
                if self.frame_count % 30 == 0:
                    avg_detect_time = sum(self.detection_times) / len(self.detection_times)
                    fps = self.frame_capture.fps
                    print(f"📊 FPS: {fps:.1f} | Detection: {avg_detect_time*1000:.1f}ms | "
                          f"Obstacles: {len(obstacles)}")

                elapsed = time.time() - loop_start
                target_frame_time = 1/60
                if elapsed < target_frame_time:
                    time.sleep(target_frame_time - elapsed)

        except KeyboardInterrupt:
            print("\n⏹ Stopping automation...")
        finally:
            self.stop()

    def _visualize(self, frame: np.ndarray, obstacles: List[dict]):
        vis_frame = frame.copy()

        for obs in obstacles:
            x, y, w, h = obs['bbox']
            color = (0, 0, 255) if obs['distance'] > 0.6 else (0, 255, 255)
            cv2.rectangle(vis_frame, (x, y), (x+w, y+h), color, 2)

            label = f"Lane {obs['lane']} ({obs['distance']:.2f})"
            cv2.putText(vis_frame, label, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        h, w = vis_frame.shape[:2]
        lane_width = w // 3
        cv2.line(vis_frame, (lane_width, 0), (lane_width, h), (255, 255, 0), 2)
        cv2.line(vis_frame, (2*lane_width, 0), (2*lane_width, h), (255, 255, 0), 2)

        current_lane_x = self.decision_engine.state.lane * lane_width + lane_width // 2
        cv2.circle(vis_frame, (current_lane_x, h - 50), 20, (0, 255, 0), -1)

        cv2.imshow('Subway Surfers Automation', vis_frame)
        cv2.waitKey(1)

    def stop(self):
        self.running = False
        self.frame_capture.stop()
        cv2.destroyAllWindows()
        print("✓ System stopped")


def main():
    WINDOW_TITLE = "scrcpy"
    USE_YOLO = False

    system = AutomationSystem(window_title=WINDOW_TITLE, use_yolo=USE_YOLO)

    if system.initialize():
        system.run()
    else:
        print("✗ Initialization failed")


if __name__ == "__main__":
    main()
