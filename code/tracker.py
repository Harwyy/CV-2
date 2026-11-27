from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class TrackerConfig:
    # Способ поиск характерных точек изображения
    detector: str = "sift"
    # Уверенность в выборе между двумя похожими вариантами
    ratio: float = 0.72
    # Минимальное число совпадений
    min_matches: int = 10
    # Число совпадений исключая шумы
    min_inliers: int = 8
    # Допустимая ошибка между предполагаемым положением точки и тем, где она найдена
    ransac_threshold: float = 4.0
    # Сглаживает положение рамки
    smoothing: float = 0.85
    max_features: int = 3000


@dataclass
class Detection:
    # Получилось ли найти объект
    found: bool
    # Координаты углов
    corners: list[list[float]] | None = None
    good_matches: int = 0
    inliers: int = 0
    reason: str = ""


class KeypointObjectTracker:
    """Ищет эталонный плоский объект на последовательности кадров."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self.detector_name, self.detector, self.matcher = self._create_features()
        self.reference_gray: np.ndarray | None = None
        self.reference_keypoints: list[cv2.KeyPoint] = []
        self.reference_descriptors: np.ndarray | None = None
        self.reference_corners: np.ndarray | None = None
        self.smoothed_corners: np.ndarray | None = None
        self.previous_gray: np.ndarray | None = None
        self.previous_corners: np.ndarray | None = None

    def _create_features(self) -> tuple[str, Any, Any]:
        requested = self.config.detector.lower()
        if requested == "sift" and hasattr(cv2, "SIFT_create"):
            detector = cv2.SIFT_create(nfeatures=self.config.max_features)
            index_params = dict(algorithm=1, trees=5)  # KD-tree
            matcher = cv2.FlannBasedMatcher(index_params, dict(checks=64))
            return "sift", detector, matcher

        detector = cv2.ORB_create(
            nfeatures=self.config.max_features,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=19,
            fastThreshold=12,
        )
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        return "orb", detector, matcher

    def set_reference(self, frame: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> None:
        """Запоминает эталон. ROI задаётся как (x, y, width, height)."""
        if roi is None:
            x, y, width, height = 0, 0, frame.shape[1], frame.shape[0]
        else:
            x, y, width, height = roi
            if width <= 0 or height <= 0 or x < 0 or y < 0:
                raise ValueError("ROI должен иметь положительный размер и неотрицательные координаты")
            if x + width > frame.shape[1] or y + height > frame.shape[0]:
                raise ValueError("ROI выходит за границы первого кадра")

        reference = frame[y : y + height, x : x + width]
        gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None or len(keypoints) < self.config.min_matches:
            raise ValueError(
                f"На эталоне найдено только {len(keypoints)} ключевых точек. "
                "Выберите более текстурированный объект или другой ROI."
            )

        if self.detector_name == "sift":
            descriptors = np.asarray(descriptors, dtype=np.float32)

        self.reference_gray = gray
        self.reference_keypoints = keypoints
        self.reference_descriptors = descriptors
        self.reference_corners = np.float32(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        ).reshape(-1, 1, 2)
        self.smoothed_corners = None
        self.previous_gray = None
        self.previous_corners = None

    def _flow_fallback(self, gray: np.ndarray) -> tuple[np.ndarray, int] | None:
        """Пытается перенести рамку с предыдущего кадра оптическим потоком."""
        if self.previous_gray is None or self.previous_corners is None:
            return None

        height, width = gray.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        polygon = np.rint(self.previous_corners.reshape(-1, 2)).astype(np.int32)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
        cv2.fillConvexPoly(mask, polygon, 255)
        mask = cv2.dilate(mask, np.ones((15, 15), dtype=np.uint8))

        points_before = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=250,
            qualityLevel=0.01,
            minDistance=4,
            blockSize=5,
            mask=mask,
        )
        if points_before is None or len(points_before) < 8:
            return None

        points_after, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            points_before,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if points_after is None or status is None:
            return None

        valid = status.ravel() == 1
        before = points_before[valid]
        after = points_after[valid]
        if len(before) < 8:
            return None

        transform, inlier_mask = cv2.findHomography(before, after, cv2.RANSAC, 3.5)
        if transform is None or inlier_mask is None:
            return None
        inliers = int(inlier_mask.ravel().sum())
        if inliers < 6:
            return None

        corners = cv2.perspectiveTransform(self.previous_corners.reshape(4, 1, 2), transform)
        valid_polygon, _ = self._validate_polygon(corners.reshape(-1, 2), gray.shape)
        if not valid_polygon:
            return None

        return corners.reshape(4, 2), inliers

    def _miss(self, gray: np.ndarray, good_matches: int, inliers: int, reason: str) -> Detection:
        flowed = self._flow_fallback(gray)
        if flowed is not None:
            corners, flow_inliers = flowed
            alpha = float(np.clip(self.config.smoothing, 0.0, 1.0))
            if self.smoothed_corners is None or alpha <= 0:
                self.smoothed_corners = corners
            else:
                self.smoothed_corners = alpha * corners + (1.0 - alpha) * self.smoothed_corners
            self.previous_gray = gray
            self.previous_corners = self.smoothed_corners.copy()
            return Detection(
                True,
                corners=self.smoothed_corners.reshape(4, 2).astype(float).tolist(),
                good_matches=good_matches,
                inliers=flow_inliers,
                reason="оптический поток",
            )

        self.previous_gray = gray
        if self.previous_corners is None and self.smoothed_corners is not None:
            self.previous_corners = self.smoothed_corners.copy()
        return Detection(False, good_matches=good_matches, inliers=inliers, reason=reason)

    def locate(self, frame: np.ndarray) -> Detection:
        if self.reference_descriptors is None or self.reference_corners is None:
            raise RuntimeError("Сначала вызовите set_reference()")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_keypoints, frame_descriptors = self.detector.detectAndCompute(gray, None)
        if frame_descriptors is None or len(frame_keypoints) < 2:
            return self._miss(gray, 0, 0, "нет дескрипторов на кадре")

        if self.detector_name == "sift":
            frame_descriptors = np.asarray(frame_descriptors, dtype=np.float32)

        pairs = self.matcher.knnMatch(self.reference_descriptors, frame_descriptors, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < self.config.ratio * pair[1].distance]
        if len(good) < self.config.min_matches:
            return self._miss(gray, len(good), 0, "недостаточно хороших совпадений")

        source_points = np.float32([self.reference_keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        target_points = np.float32([frame_keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(
            source_points,
            target_points,
            cv2.RANSAC,
            self.config.ransac_threshold,
        )
        if homography is None or mask is None:
            return self._miss(gray, len(good), 0, "гомография не найдена")

        inliers = int(mask.ravel().sum())
        if inliers < self.config.min_inliers:
            return self._miss(gray, len(good), inliers, "недостаточно RANSAC-инлаеров")

        corners = cv2.perspectiveTransform(self.reference_corners, homography).reshape(4, 2)
        valid, reason = self._validate_polygon(corners, frame.shape)
        if not valid:
            return self._miss(gray, len(good), inliers, reason)

        alpha = float(np.clip(self.config.smoothing, 0.0, 1.0))
        if self.smoothed_corners is None or alpha <= 0:
            self.smoothed_corners = corners
        else:
            self.smoothed_corners = alpha * corners + (1.0 - alpha) * self.smoothed_corners

        self.previous_gray = gray
        self.previous_corners = self.smoothed_corners.reshape(4, 1, 2).copy()

        return Detection(
            True,
            corners=self.smoothed_corners.astype(float).tolist(),
            good_matches=len(good),
            inliers=inliers,
        )

    @staticmethod
    def _validate_polygon(corners: np.ndarray, frame_shape: tuple[int, ...]) -> tuple[bool, str]:
        if not np.isfinite(corners).all():
            return False, "некорректные координаты рамки"
        polygon = corners.astype(np.float32)
        if not cv2.isContourConvex(polygon):
            return False, "рамка не является выпуклой"

        height, width = frame_shape[:2]
        area = abs(float(cv2.contourArea(polygon)))
        frame_area = float(width * height)
        if area < 0.002 * frame_area or area > 1.35 * frame_area:
            return False, "неправдоподобная площадь рамки"

        margin_x, margin_y = 0.5 * width, 0.5 * height
        if (
            polygon[:, 0].min() < -margin_x
            or polygon[:, 0].max() > width + margin_x
            or polygon[:, 1].min() < -margin_y
            or polygon[:, 1].max() > height + margin_y
        ):
            return False, "рамка слишком далеко за границами кадра"

        edge_lengths = np.linalg.norm(polygon - np.roll(polygon, 1, axis=0), axis=1)
        if edge_lengths.min() < 4 or edge_lengths.max() / edge_lengths.min() > 25:
            return False, "вырожденная форма рамки"
        return True, ""


def draw_detection(frame: np.ndarray, detection: Detection, label: str) -> np.ndarray:
    result = frame.copy()
    if not detection.found or detection.corners is None:
        cv2.putText(result, "Object not found", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return result

    corners = np.rint(np.asarray(detection.corners)).astype(np.int32)
    cv2.polylines(result, [corners], True, (0, 255, 0), 3, cv2.LINE_AA)
    anchor = corners[np.argmin(corners[:, 1])]
    text_origin = (max(8, int(anchor[0])), max(28, int(anchor[1]) - 10))
    text = f"{label} | inliers: {detection.inliers}"
    cv2.putText(result, text, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(result, text, text_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
    return result


def parse_roi(value: str | None) -> tuple[int, int, int, int] | None:
    if value is None:
        return None
    try:
        parts = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI задаётся целыми числами: x,y,width,height") from exc
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI должен содержать четыре числа: x,y,width,height")
    return parts


def process_video(
    input_path: Path,
    output_path: Path,
    config: TrackerConfig,
    label: str,
    roi: tuple[int, int, int, int] | None = None,
    trajectory_path: Path | None = None,
    show: bool = False,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Не удалось открыть видео: {input_path}")

    ok, first_frame = capture.read()
    if not ok:
        capture.release()
        raise ValueError("Видео не содержит кадров")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    height, width = first_frame.shape[:2]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Не удалось создать выходное видео: {output_path}")

    tracker = KeypointObjectTracker(config)
    tracker.set_reference(first_frame, roi)
    trajectory: list[dict[str, Any]] = []
    found_count = 0
    frame_index = 0

    try:
        frame = first_frame
        while True:
            detection = tracker.locate(frame)
            if detection.found:
                found_count += 1
            trajectory.append({"frame": frame_index, **asdict(detection)})
            rendered = draw_detection(frame, detection, label)
            writer.write(rendered)

            if show:
                cv2.imshow("Keypoint object tracking", rendered)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            frame_index += 1
            ok, frame = capture.read()
            if not ok:
                break
    finally:
        capture.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    if trajectory_path is not None:
        trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        trajectory_path.write_text(json.dumps(trajectory, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "input": str(input_path),
        "output": str(output_path),
        "detector": tracker.detector_name,
        "reference_keypoints": len(tracker.reference_keypoints),
        "frames": frame_index,
        "found": found_count,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Трекинг плоского объекта по ключевым точкам")
    parser.add_argument("input", type=Path, help="путь к входному видео")
    parser.add_argument("output", type=Path, help="путь к размеченному MP4")
    parser.add_argument("--label", default="Tracked object", help="подпись над рамкой")
    parser.add_argument("--detector", choices=("sift", "orb"), default="sift")
    parser.add_argument("--roi", type=parse_roi, help="область объекта на первом кадре: x,y,width,height")
    parser.add_argument("--ratio", type=float, default=0.72, help="порог ratio test Лоу")
    parser.add_argument("--min-matches", type=int, default=10)
    parser.add_argument("--min-inliers", type=int, default=8)
    parser.add_argument("--ransac-threshold", type=float, default=4.0)
    parser.add_argument("--smoothing", type=float, default=0.85, help="0 — без сглаживания, 1 — без инерции")
    parser.add_argument("--trajectory", type=Path, help="сохранить результаты каждого кадра в JSON")
    parser.add_argument("--show", action="store_true", help="показывать результат в окне (q/Esc — выход)")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = TrackerConfig(
        detector=args.detector,
        ratio=args.ratio,
        min_matches=args.min_matches,
        min_inliers=args.min_inliers,
        ransac_threshold=args.ransac_threshold,
        smoothing=args.smoothing,
    )
    try:
        stats = process_video(
            args.input,
            args.output,
            config,
            args.label,
            args.roi,
            args.trajectory,
            args.show,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
