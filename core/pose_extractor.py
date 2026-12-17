"""
HOTVER MOTION CONTROL - DWPose Whole-Body Pose Extractor
Trích xuất chuyển động toàn thân (cơ thể, tay, chân, đầu, khuôn mặt, bàn tay - 133 keypoints)
bằng DWPose ONNX (yolox_l.onnx + dw-ll_ucoco_384.onnx từ yzd-v/DWPose).
Hỗ trợ căn chỉnh tỷ lệ cơ thể giữa video mẫu và ảnh nhân vật + xuất video xem trước pose skeleton.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.video_processor import save_frames_to_mp4
from utils.logger import get_logger

logger = get_logger("pose_extractor")

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class PoseDetectionError(RuntimeError):
    """Lỗi khi không phát hiện được nhân vật hoặc pose trong ảnh/video."""


# Bảng màu chuẩn OpenPose cho 18 khớp cơ thể
_BODY_LIMB_SEQ = [
    [2, 3], [2, 6], [3, 4], [4, 5], [6, 7], [7, 8], [2, 9], [9, 10],
    [10, 11], [2, 12], [12, 13], [13, 14], [2, 1], [1, 15], [15, 17],
    [1, 16], [16, 18],
]
_BODY_COLORS = [
    [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0],
    [85, 255, 0], [0, 255, 0], [0, 255, 85], [0, 255, 170], [0, 255, 255],
    [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255], [170, 0, 255],
    [255, 0, 255], [255, 0, 170], [255, 0, 85],
]
_HAND_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [0, 9], [9, 10], [10, 11], [11, 12],
    [0, 13], [13, 14], [14, 15], [15, 16],
    [0, 17], [17, 18], [18, 19], [19, 20],
]


@dataclass
class PoseFrameResult:
    body: np.ndarray        # (18, 2) normalized [0, 1]
    body_score: np.ndarray  # (18,)
    hands: np.ndarray       # (2, 21, 2)
    hands_score: np.ndarray # (2, 21)
    faces: np.ndarray       # (1, 68, 2)
    faces_score: np.ndarray # (1, 68)
    detected: bool


def _nms(boxes: np.ndarray, scores: np.ndarray, nms_thr: float) -> List[int]:
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= nms_thr)[0]
        order = order[inds + 1]
    return keep


def _yolox_preprocess(img_bgr: np.ndarray, input_size: Tuple[int, int] = (640, 640)) -> Tuple[np.ndarray, float]:
    padded = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
    r = min(input_size[0] / img_bgr.shape[0], input_size[1] / img_bgr.shape[1])
    resized = cv2.resize(
        img_bgr,
        (int(img_bgr.shape[1] * r), int(img_bgr.shape[0] * r)),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.uint8)
    padded[: int(img_bgr.shape[0] * r), : int(img_bgr.shape[1] * r)] = resized
    padded = padded.transpose((2, 0, 1))
    return np.ascontiguousarray(padded, dtype=np.float32), r


def _yolox_postprocess(outputs: np.ndarray, img_size: Tuple[int, int] = (640, 640)) -> np.ndarray:
    grids = []
    expanded_strides = []
    strides = [8, 16, 32]
    hsizes = [img_size[0] // s for s in strides]
    wsizes = [img_size[1] // s for s in strides]
    for hsize, wsize, stride in zip(hsizes, wsizes, strides):
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
        grids.append(grid)
        shape = grid.shape[:2]
        expanded_strides.append(np.full((*shape, 1), stride))
    grids_arr = np.concatenate(grids, 1)
    strides_arr = np.concatenate(expanded_strides, 1)
    outputs[..., :2] = (outputs[..., :2] + grids_arr) * strides_arr
    outputs[..., 2:4] = np.exp(outputs[..., 2:4]) * strides_arr
    return outputs


def _get_affine_transform(center: np.ndarray, scale: np.ndarray, output_size: Tuple[int, int]) -> np.ndarray:
    src_w = scale[0]
    dst_w, dst_h = output_size
    src_dir = np.array([0.0, src_w * -0.5], dtype=np.float32)
    dst_dir = np.array([0.0, dst_w * -0.5], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center
    src[1, :] = center + src_dir
    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32) + dst_dir

    # Third point (90 deg rotation)
    direct = src[0, :] - src[1, :]
    src[2, :] = src[1, :] + np.array([-direct[1], direct[0]], dtype=np.float32)
    direct_d = dst[0, :] - dst[1, :]
    dst[2, :] = dst[1, :] + np.array([-direct_d[1], direct_d[0]], dtype=np.float32)

    return cv2.getAffineTransform(src, dst)


def _convert_coco133_to_openpose(keypoints: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Chuyển đổi 133 keypoints COCO-WholeBody của DWPose sang chuẩn OpenPose (18 body + 68 face + 42 hands)."""
    # Tính khớp cổ (neck) = trung điểm vai trái (5) và vai phải (6)
    neck = (keypoints[5] + keypoints[6]) / 2.0
    neck_score = min(scores[5], scores[6]) if (scores[5] > 0.3 and scores[6] > 0.3) else 0.0

    # OpenPose 18 body order mapped from COCO 17 + neck
    openpose_idx = [0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
    body_kpts = np.zeros((18, 2), dtype=np.float32)
    body_scores = np.zeros((18,), dtype=np.float32)
    for i, c_idx in enumerate(openpose_idx):
        if c_idx == -1:
            body_kpts[i] = neck
            body_scores[i] = neck_score
        else:
            body_kpts[i] = keypoints[c_idx]
            body_scores[i] = scores[c_idx]

    # Ghép lại: 18 body + 68 face (23..90) + 21 left hand (91..111) + 21 right hand (112..132)
    face_kpts = keypoints[23:91]
    face_scores = scores[23:91]
    lhand_kpts = keypoints[91:112]
    lhand_scores = scores[91:112]
    rhand_kpts = keypoints[112:133]
    rhand_scores = scores[112:133]

    full_kpts = np.concatenate([body_kpts, face_kpts, lhand_kpts, rhand_kpts], axis=0)
    full_scores = np.concatenate([body_scores, face_scores, lhand_scores, rhand_scores], axis=0)
    return full_kpts, full_scores


class DWPoseExtractor:
    """Bộ trích xuất pose toàn thân thực tế bằng ONNX Runtime (không cần MMCV)."""

    def __init__(self, det_onnx_path: Path, pose_onnx_path: Path):
        if ort is None:
            raise ImportError(
                "Thư viện onnxruntime chưa được cài đặt. "
                "Vui lòng chạy install.sh hoặc cài đặt onnxruntime-gpu / onnxruntime."
            )
        if not det_onnx_path.exists() or not pose_onnx_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy trọng số DWPose ONNX tại {det_onnx_path} và {pose_onnx_path}."
            )

        available_providers = ort.get_available_providers()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in available_providers
            else ["CPUExecutionProvider"]
        )
        logger.info("Khởi tạo DWPose ONNX với providers=%s", providers)
        self.det_session = ort.InferenceSession(str(det_onnx_path), providers=providers)
        self.pose_session = ort.InferenceSession(str(pose_onnx_path), providers=providers)

    def _detect_person_box(self, img_bgr: np.ndarray, score_thr: float = 0.35) -> Optional[np.ndarray]:
        inp, ratio = _yolox_preprocess(img_bgr, (640, 640))
        ort_inputs = {self.det_session.get_inputs()[0].name: inp[None, :, :, :]}
        output = self.det_session.run(None, ort_inputs)[0]
        preds = _yolox_postprocess(output, (640, 640))[0]

        boxes = preds[:, :4]
        scores = preds[:, 4:5] * preds[:, 5:]
        boxes_xyxy = np.ones_like(boxes)
        boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
        boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
        boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
        boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
        boxes_xyxy /= ratio

        # Class 0 là 'person' trong COCO
        person_scores = scores[:, 0]
        valid = person_scores > score_thr
        if not np.any(valid):
            return None

        valid_boxes = boxes_xyxy[valid]
        valid_scores = person_scores[valid]
        keep = _nms(valid_boxes, valid_scores, nms_thr=0.45)
        if not keep:
            return None

        # Chọn nhân vật chính (diện tích * độ tin cậy lớn nhất)
        best_idx = max(
            keep,
            key=lambda i: max(1.0, (valid_boxes[i, 2] - valid_boxes[i, 0]) * (valid_boxes[i, 3] - valid_boxes[i, 1]))
            * float(valid_scores[i]),
        )
        box = valid_boxes[best_idx]
        h, w = img_bgr.shape[:2]
        box[0] = np.clip(box[0], 0, w - 1)
        box[1] = np.clip(box[1], 0, h - 1)
        box[2] = np.clip(box[2], 0, w - 1)
        box[3] = np.clip(box[3], 0, h - 1)
        return box

    def extract_frame_pose(self, frame_rgb: np.ndarray) -> PoseFrameResult:
        h, w = frame_rgb.shape[:2]
        img_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        box = self._detect_person_box(img_bgr)
        if box is None:
            return PoseFrameResult(
                body=np.zeros((18, 2), dtype=np.float32),
                body_score=np.zeros((18,), dtype=np.float32),
                hands=np.zeros((2, 21, 2), dtype=np.float32),
                hands_score=np.zeros((2, 21), dtype=np.float32),
                faces=np.zeros((1, 68, 2), dtype=np.float32),
                faces_score=np.zeros((1, 68), dtype=np.float32),
                detected=False,
            )

        # DWPose input size: (288, 384) -> (width=288, height=384)
        pose_in_shape = self.pose_session.get_inputs()[0].shape
        model_h = int(pose_in_shape[2]) if isinstance(pose_in_shape[2], int) else 384
        model_w = int(pose_in_shape[3]) if isinstance(pose_in_shape[3], int) else 288

        x1, y1, x2, y2 = box
        center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        aspect = model_w / float(model_h)
        if bw > aspect * bh:
            bh = bw / aspect
        else:
            bw = bh * aspect
        scale = np.array([bw * 1.25, bh * 1.25], dtype=np.float32)

        warp_mat = _get_affine_transform(center, scale, (model_w, model_h))
        cropped = cv2.warpAffine(img_bgr, warp_mat, (model_w, model_h), flags=cv2.INTER_LINEAR)

        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        norm_img = ((cropped.astype(np.float32) - mean) / std).transpose(2, 0, 1)[None, ...]

        simcc_x, simcc_y = self.pose_session.run(
            None, {self.pose_session.get_inputs()[0].name: norm_img}
        )
        # Giải mã SimCC (split_ratio = 2.0)
        x_locs = np.argmax(simcc_x, axis=2)[0]
        y_locs = np.argmax(simcc_y, axis=2)[0]
        max_val_x = np.amax(simcc_x, axis=2)[0]
        max_val_y = np.amax(simcc_y, axis=2)[0]
        scores = np.minimum(max_val_x, max_val_y)

        # Chuyển ngược từ hệ tọa độ crop về ảnh gốc
        kpts_crop = np.stack([x_locs / 2.0, y_locs / 2.0], axis=-1).astype(np.float32)
        kpts_orig = kpts_crop / np.array([model_w, model_h], dtype=np.float32) * scale + center - scale / 2.0

        openpose_kpts, openpose_scores = _convert_coco133_to_openpose(kpts_orig, scores)
        # Chuẩn hóa tọa độ về [0, 1]
        norm_kpts = openpose_kpts.copy()
        norm_kpts[:, 0] /= float(w)
        norm_kpts[:, 1] /= float(h)

        body = norm_kpts[:18]
        body_score = openpose_scores[:18]
        faces = norm_kpts[18:86][None, ...]
        faces_score = openpose_scores[18:86][None, ...]
        hands = np.stack([norm_kpts[86:107], norm_kpts[107:128]], axis=0)
        hands_score = np.stack([openpose_scores[86:107], openpose_scores[107:128]], axis=0)

        valid_joints = int(np.sum(body_score > 0.3))
        return PoseFrameResult(
            body=body,
            body_score=body_score,
            hands=hands,
            hands_score=hands_score,
            faces=faces,
            faces_score=faces_score,
            detected=valid_joints >= 5,
        )

    def extract_sequence_and_align(
        self,
        ref_image: Image.Image,
        video_frames_rgb: List[np.ndarray],
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[List[np.ndarray], PoseFrameResult]:
        """
        Trích xuất pose từ ảnh nhân vật và toàn bộ chuỗi khung hình video mẫu,
        căn chỉnh tỷ lệ/vị trí khung xương theo ảnh nhân vật và vẽ thành chuỗi khung hình skeleton RGB.
        """
        ref_rgb = np.array(ref_image.convert("RGB"))
        ref_pose = self.extract_frame_pose(ref_rgb)
        if not ref_pose.detected:
            raise PoseDetectionError(
                "Không phát hiện được nhân vật hoặc tư thế trong ảnh nhân vật. "
                "Vui lòng chọn ảnh rõ mặt và phần thân người."
            )

        raw_poses: List[PoseFrameResult] = []
        detected_count = 0
        total = len(video_frames_rgb)
        for idx, frame in enumerate(video_frames_rgb):
            if cancel_check and cancel_check():
                raise InterruptedError("Tác vụ đã bị hủy bởi người dùng trong quá trình trích xuất pose.")
            pose = self.extract_frame_pose(frame)
            if pose.detected:
                detected_count += 1
            elif raw_poses:
                # Giữ pose gần nhất nếu 1 khung hình bị mờ chuyển động nhẹ
                pose = raw_poses[-1]
            raw_poses.append(pose)
            if progress_cb and (idx % max(1, total // 20) == 0 or idx == total - 1):
                progress_cb((idx + 1) / total, f"Đang trích xuất pose khung hình {idx + 1}/{total}...")

        if detected_count < max(2, int(total * 0.15)):
            raise PoseDetectionError(
                "Không phát hiện đủ tư thế chuyển động trong video tham chiếu "
                f"(chỉ nhận diện được {detected_count}/{total} khung hình). "
                "Vui lòng chọn video có nhân vật rõ ràng, đủ ánh sáng."
            )

        # Căn chỉnh tỷ lệ cơ thể từ video mẫu sang tỷ lệ nhân vật trong ảnh tham chiếu
        aligned_poses = align_poses_to_reference(ref_pose, raw_poses)

        h, w = ref_rgb.shape[:2]
        skeleton_frames = [draw_pose_canvas(p, w, h) for p in aligned_poses]
        return skeleton_frames, ref_pose


def align_poses_to_reference(
    ref_pose: PoseFrameResult,
    seq_poses: List[PoseFrameResult],
) -> List[PoseFrameResult]:
    """Căn chỉnh kích thước & tâm khung xương của chuỗi video theo khung xương ảnh nhân vật."""
    first_valid = next((p for p in seq_poses if p.detected), None)
    if first_valid is None or not ref_pose.detected:
        return seq_poses

    def _torso_metrics(pose: PoseFrameResult) -> Tuple[np.ndarray, float]:
        # Dùng cổ (1), vai (2,5), hông (8,11) nếu có
        idxs = [1, 2, 5, 8, 11]
        valid = [i for i in idxs if pose.body_score[i] > 0.3]
        if len(valid) < 2:
            valid = [i for i in range(18) if pose.body_score[i] > 0.3]
        pts = pose.body[valid]
        center = np.mean(pts, axis=0)
        span = float(np.linalg.norm(np.max(pts, axis=0) - np.min(pts, axis=0)))
        return center, max(span, 0.05)

    ref_center, ref_span = _torso_metrics(ref_pose)
    vid_center, vid_span = _torso_metrics(first_valid)
    scale = float(np.clip(ref_span / vid_span, 0.5, 2.0))
    offset = ref_center - vid_center * scale

    aligned: List[PoseFrameResult] = []
    for p in seq_poses:
        aligned.append(
            PoseFrameResult(
                body=p.body * scale + offset,
                body_score=p.body_score.copy(),
                hands=p.hands * scale + offset,
                hands_score=p.hands_score.copy(),
                faces=p.faces * scale + offset,
                faces_score=p.faces_score.copy(),
                detected=p.detected,
            )
        )
    return aligned


def draw_pose_canvas(pose: PoseFrameResult, width: int, height: int) -> np.ndarray:
    """Vẽ khung xương toàn thân chuẩn OpenPose/DWPose (body + hands + face) trên nền đen."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if not pose.detected:
        return canvas

    stick_width = max(2, int(round(min(width, height) / 140.0)))

    # 1. Vẽ thân người (limbs + joints)
    for limb_idx, (i1, i2) in enumerate(_BODY_LIMB_SEQ):
        a, b = i1 - 1, i2 - 1
        if pose.body_score[a] < 0.3 or pose.body_score[b] < 0.3:
            continue
        x1, y1 = pose.body[a, 0] * width, pose.body[a, 1] * height
        x2, y2 = pose.body[b, 0] * width, pose.body[b, 1] * height
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        length = math.hypot(x1 - x2, y1 - y2)
        if length < 1.0:
            continue
        angle = math.degrees(math.atan2(y1 - y2, x1 - x2))
        polygon = cv2.ellipse2Poly(
            (int(mx), int(my)), (int(length / 2.0), stick_width), int(angle), 0, 360, 1
        )
        color = tuple(int(c * 0.65) for c in _BODY_COLORS[limb_idx % len(_BODY_COLORS)])
        cv2.fillConvexPoly(canvas, polygon, color)

    for j in range(18):
        if pose.body_score[j] < 0.3:
            continue
        x, y = int(pose.body[j, 0] * width), int(pose.body[j, 1] * height)
        cv2.circle(canvas, (x, y), stick_width + 1, _BODY_COLORS[j % len(_BODY_COLORS)], thickness=-1)

    # 2. Vẽ hai bàn tay (21 khớp mỗi bàn tay)
    for hand_idx in range(2):
        hand_pts = pose.hands[hand_idx]
        hand_sc = pose.hands_score[hand_idx]
        for edge_idx, (e1, e2) in enumerate(_HAND_EDGES):
            if hand_sc[e1] < 0.3 or hand_sc[e2] < 0.3:
                continue
            p1 = (int(hand_pts[e1, 0] * width), int(hand_pts[e1, 1] * height))
            p2 = (int(hand_pts[e2, 0] * width), int(hand_pts[e2, 1] * height))
            hue_color = _BODY_COLORS[edge_idx % len(_BODY_COLORS)]
            cv2.line(canvas, p1, p2, hue_color, max(1, stick_width // 2))
        for k in range(21):
            if hand_sc[k] < 0.3:
                continue
            pt = (int(hand_pts[k, 0] * width), int(hand_pts[k, 1] * height))
            cv2.circle(canvas, pt, max(1, stick_width // 2), (255, 255, 255), thickness=-1)

    # 3. Vẽ các điểm khuôn mặt (68 điểm)
    face_pts = pose.faces[0]
    face_sc = pose.faces_score[0]
    for f_idx in range(68):
        if face_sc[f_idx] < 0.3:
            continue
        pt = (int(face_pts[f_idx, 0] * width), int(face_pts[f_idx, 1] * height))
        cv2.circle(canvas, pt, max(1, stick_width // 2), (255, 255, 255), thickness=-1)

    return canvas


def render_pose_preview_video(
    skeleton_frames: List[np.ndarray],
    output_path: Path,
    fps: float,
) -> Path:
    """Xuất chuỗi khung hình pose skeleton ra file MP4 để người dùng xem trước."""
    return save_frames_to_mp4(skeleton_frames, output_path, fps=fps)
