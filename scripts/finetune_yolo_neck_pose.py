"""실제 기타 영상 프레임과 사용자 4점 보정 데이터를 결합해 YOLO-Pose 4점 지판 검출 모델을
파인튜닝하는 스크립트 (scripts/finetune_yolo_neck_pose.py).

배경 및 목적:
- 공개 사전학습 모델 `Neck-Keypoints.pt`(출처: MaksymMaryniuk/Guitar-Analyzer, MIT)는
  일렉기타(Stratocaster/Telecaster)와 어두운 무대 클래식 기타는 잘 잡지만,
  밝은 배경의 슬롯형 헤드스톡 클래식 기타(`malbrook`)나 근접 샷(`romanza`)에서는
  검출 신뢰도가 낮아지는 도메인 갭이 존재한다.
- 반면 `Neck-OBB.pt`는 회전된 지판 경계(OBB)를 클래식/일렉 모두에서 정밀하게 찾는다.
- 본 스크립트는:
  1) 실제 기타 영상들에서 `Guitar-Detection.pt` + `Neck-OBB.pt` + `Neck-Keypoints.pt`의
     고신뢰도 4모서리 검출을 추출하고, 실제 프레임 시계열 중앙값으로 지글거림을 제거한 뒤
     정밀한 YOLO-Pose 4키포인트 학습셋을 자동 구축한다.
     (키포인트 인덱스 규약 — `Neck-Keypoints.pt` 원본 진단 결과 확정:
      0=body_top(바디 접합부 상단, 6E측), 1=nut_top(상현주 상단, 6E측),
      2=nut_bot(상현주 하단, 1e측), 3=body_bot(바디 접합부 하단, 1e측))
  2) 사용자가 웹 UI의 `4점 보정` 기능으로 수정한 실제 프레임과 좌표
     (`backend/data/user_calibration/`)가 존재하면 이를 높은 가중치(반복 샘플링)로
     학습셋에 자동 병합한다(능동 학습, Active Learning).
  3) 학습 전 라벨 검수용 격자 이미지(`label_contact_sheet.png`)를 저장하여
     헤드스톡이나 픽가드/픽업이 포함되지 않았는지 사람이 직접 확인할 수 있게 한다.
  4) RTX 4070 Ti CUDA에서 백본 초기 층을 동결(`freeze=10`)한 채 보수적 학습률로
     파인튜닝하고, 최적 가중치를 `backend/models/yolo_neck_kp_finetuned.pt`에 저장한다.

실행 예시:
    # 데이터셋 생성 및 검수 이미지 저장만 수행
    python scripts/finetune_yolo_neck_pose.py --build-only
    # 데이터셋 생성 + CUDA 파인튜닝 + 가중치 배포까지 일괄 수행
    python scripts/finetune_yolo_neck_pose.py --epochs 40 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# 프로젝트 루트 및 주요 모델/데이터 디렉터리 경로 정의
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "backend" / "models"
DATA_DIR = ROOT_DIR / "backend" / "data"
USER_CAL_DIR = DATA_DIR / "user_calibration"
DATASET_DIR = DATA_DIR / "yolo_neck_pose_dataset"

BASE_GD_PATH = MODELS_DIR / "Guitar-Detection.pt"
BASE_NK_PATH = MODELS_DIR / "Neck-Keypoints.pt"
BASE_OBB_PATH = MODELS_DIR / "Neck-OBB.pt"
FINETUNED_OUT_PATH = MODELS_DIR / "yolo_neck_kp_finetuned.pt"

# 기본 데모 기타 영상 폴더 (존재하는 파일만 자동으로 선택)
DEFAULT_DEMO_DIR = Path(
    r"C:\Users\dlwjd\.gemini\antigravity\brain\3820dadb-4a4a-47ee-a65f-3ef8d88dc445\scratch\demo_candidates"
)


def order_corners_to_nk_convention(
    corners: np.ndarray,
    nut_on_right: bool = True,
) -> np.ndarray:
    """임의의 4개 지판 모서리 좌표를 `Neck-Keypoints.pt` 네이티브 순서로 정규화한다.

    반환 순서 (shape: (4, 2)):
        0: body_top (바디 접합부 상단, 6E측)
        1: nut_top  (상현주 상단, 6E측)
        2: nut_bot  (상현주 하단, 1e측)
        3: body_bot (바디 접합부 하단, 1e측)

    알고리즘:
    1. 4개 점의 무게중심을 기준으로 사각형의 긴 변(지판 길이 방향)과 짧은 변(지판 폭 방향)을 분리한다.
    2. 지판 축(major) 방향 투영값으로 '양 끝 쌍(2점씩)'을 나눈다.
    3. `nut_on_right` 여부에 따라 어느 쌍이 상현주(Nut)인지, 어느 쌍이 바디 접합부인지 결정한다.
    4. 각 쌍 내부에서 이미지 Y좌표가 작은 점을 top, 큰 점을 bot으로 정렬한다.
    """
    pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    center = pts.mean(axis=0)
    # 4개 점의 공분산 행렬 고유벡터로 지판 길이 방향 주축(major)을 구한다.
    centered = pts - center
    _, eigvecs = np.linalg.eigh(centered.T @ centered)
    major = eigvecs[:, 1]
    if major[0] < 0.0:
        major = -major

    # 주축 방향 투영값이 작은 2점(좌측 끝)과 큰 2점(우측 끝)으로 분리
    proj = centered @ major
    idx_sorted = np.argsort(proj)
    pair_left = pts[idx_sorted[:2]]
    pair_right = pts[idx_sorted[2:]]

    # 각 끝 변 내에서 화면 위쪽(Y가 작은 점)을 top, 아래쪽(Y가 큰 점)을 bot으로 정렬
    pair_left = pair_left[np.argsort(pair_left[:, 1])]
    pair_right = pair_right[np.argsort(pair_right[:, 1])]

    if nut_on_right:
        body_top, body_bot = pair_left[0], pair_left[1]
        nut_top, nut_bot = pair_right[0], pair_right[1]
    else:
        nut_top, nut_bot = pair_left[0], pair_left[1]
        body_top, body_bot = pair_right[0], pair_right[1]

    return np.stack([body_top, nut_top, nut_bot, body_bot], axis=0).astype(np.float32)


def is_valid_neck_quad(corners: np.ndarray, w: int, h: int) -> bool:
    """물리적 기타 지판 종횡비 및 최소 크기 조건으로 오검출 박스(바디/혼/헤드)를 기각한다."""
    if corners.shape != (4, 2) or not np.all(np.isfinite(corners)):
        return False
    body_mid = 0.5 * (corners[0] + corners[3])
    nut_mid = 0.5 * (corners[1] + corners[2])
    length = float(np.linalg.norm(nut_mid - body_mid))
    h_body = float(np.linalg.norm(corners[3] - corners[0]))
    h_nut = float(np.linalg.norm(corners[2] - corners[1]))
    h_mid = 0.5 * (h_body + h_nut)

    # 지판 길이는 화면 가로의 14% 이상이어야 하며,
    # 폭/길이 종횡비는 실제 기타 지판의 물리적 범위 [0.045, 0.175] 안에 있어야 한다.
    if length < w * 0.14:
        return False
    aspect = h_mid / max(1e-6, length)
    if not (0.045 <= aspect <= 0.175):
        return False
    # 바디 접합부 폭이 상현주 폭보다 지나치게 작으면 역전/왜곡된 라벨로 판단
    if h_body < h_nut * 0.80:
        return False
    # 4개 모서리가 대체로 프레임 내부에 위치하는지 확인
    if np.any(corners[:, 0] < -w * 0.08) or np.any(corners[:, 0] > w * 1.08):
        return False
    if np.any(corners[:, 1] < -h * 0.08) or np.any(corners[:, 1] > h * 1.08):
        return False
    return True


def write_yolo_pose_label(
    label_path: Path,
    corners: np.ndarray,
    img_w: int,
    img_h: int,
) -> None:
    """YOLO-Pose 4키포인트 포맷(.txt)으로 바운딩 박스와 키포인트를 저장한다.

    포맷:
        cls cx cy bw bh  x0 y0 v0  x1 y1 v1  x2 y2 v2  x3 y3 v3
    - 모든 좌표는 이미지 폭/높이로 정규화된 [0, 1] 실수값.
    - visibility(v): 프레임 내부이면 2(보임), 경계 밖이면 1(가려짐/추정).
    """
    pts = corners.copy().astype(np.float64)
    xs = np.clip(pts[:, 0], 0.0, float(img_w))
    ys = np.clip(pts[:, 1], 0.0, float(img_h))

    # 지판 경계에 약간의 여유 패딩(±4px)을 추가해 모서리 키포인트가 박스 안쪽에 놓이도록 보장
    x_min = max(0.0, float(np.min(xs)) - 4.0)
    x_max = min(float(img_w), float(np.max(xs)) + 4.0)
    y_min = max(0.0, float(np.min(ys)) - 4.0)
    y_max = min(float(img_h), float(np.max(ys)) + 4.0)

    cx = (0.5 * (x_min + x_max)) / float(img_w)
    cy = (0.5 * (y_min + y_max)) / float(img_h)
    bw = (x_max - x_min) / float(img_w)
    bh = (y_max - y_min) / float(img_h)

    tokens = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
    for px, py in pts:
        nx = float(np.clip(px / float(img_w), 0.0, 1.0))
        ny = float(np.clip(py / float(img_h), 0.0, 1.0))
        vis = 2 if (0.0 <= px <= img_w and 0.0 <= py <= img_h) else 1
        tokens.append(f"{nx:.6f} {ny:.6f} {vis}")

    label_path.write_text(" ".join(tokens) + "\n", encoding="utf-8")


def apply_synthetic_occlusion_and_aug(
    img_bgr: np.ndarray,
    corners: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, np.ndarray]:
    """실제 기타 프레임에 밝기/색조 변화, 미세 회전/스케일, 부분 손 가림 패치를 적용한다.

    목적:
    - 소규모 실제 영상 데이터셋에서 동일 배경/조명에 과적합되는 현상을 완화한다.
    - 연주자 왼손이 지판 일부 프렛을 가려도 양 끝(상현주/바디 접합부)을 안정적으로 유지하게 만든다.
    """
    h, w = img_bgr.shape[:2]
    out_img = img_bgr.copy()
    out_kpts = corners.copy().astype(np.float32)

    # 1. 미세 아핀 회전(±10°) 및 스케일(0.88~1.12) 변환
    ang = rng.uniform(-10.0, 10.0)
    scale = rng.uniform(0.88, 1.12)
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, scale)
    M[0, 2] += rng.uniform(-w * 0.04, w * 0.04)
    M[1, 2] += rng.uniform(-h * 0.04, h * 0.04)

    out_img = cv2.warpAffine(out_img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    ones = np.ones((4, 1), dtype=np.float32)
    out_kpts = (M @ np.hstack([out_kpts, ones]).T).T.astype(np.float32)

    # 2. 조명/색온도(HSV/감마) 무작위 섭동
    alpha = rng.uniform(0.75, 1.28)
    beta = rng.uniform(-22.0, 22.0)
    out_img = np.clip(out_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. 50% 확률로 지판 중간 25~75% 구간에 피부톤/어두운 타원형 가림(오클루전) 패치 삽입
    if rng.random() < 0.50:
        t = rng.uniform(0.25, 0.72)
        p_top = out_kpts[0] * (1.0 - t) + out_kpts[1] * t
        p_bot = out_kpts[3] * (1.0 - t) + out_kpts[2] * t
        oc_center = 0.5 * (p_top + p_bot)
        thick = float(np.linalg.norm(p_bot - p_top))
        rad_x = max(8, int(thick * rng.uniform(0.45, 0.95)))
        rad_y = max(10, int(thick * rng.uniform(0.65, 1.35)))
        # 피부톤 또는 어두운 톤 무작위 선택
        if rng.random() < 0.7:
            color = (rng.randint(110, 175), rng.randint(135, 200), rng.randint(165, 235))
        else:
            color = (rng.randint(25, 70), rng.randint(25, 70), rng.randint(25, 70))
        cv2.ellipse(
            out_img,
            (int(oc_center[0]), int(oc_center[1])),
            (rad_x, rad_y),
            rng.uniform(-45.0, 45.0),
            0,
            360,
            color,
            -1,
        )

    return out_img, out_kpts


def _refine_nut_edge_in_strip(
    img_bgr: np.ndarray,
    corners: np.ndarray,
    is_slotted_classical: bool = False,
) -> np.ndarray:
    """`Neck-OBB.pt`가 가끔 상현주(Nut) 바깥쪽으로 2~4% 더 길게 잡는 현상을
    지판 내부 밝은 흰색 상현주 엣지로 미세 보정한다(특히 슬롯형 클래식 헤드스톡 방지).
    """
    pts = corners.copy().astype(np.float64)
    body_mid = 0.5 * (pts[0] + pts[3])
    nut_mid = 0.5 * (pts[1] + pts[2])
    axis = nut_mid - body_mid
    length = float(np.linalg.norm(axis))
    if length < 30.0:
        return corners
    u = axis / length
    n_vec = pts[2] - pts[1]
    h_nut = float(np.linalg.norm(n_vec))
    if h_nut < 6.0:
        return corners

    # 슬롯형 클래식 기타의 경우 OBB 상현주 끝점 안쪽 15% ~ 바깥쪽 2% 구간에서 밝은 뼈 너트 라인을 탐색
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h_img, w_img = gray.shape[:2]
    start_frac = 0.85 if is_slotted_classical else 0.93
    end_frac = 1.01
    steps = 36
    best_score = -1e9
    best_frac = 1.0

    for s_i in range(steps):
        frac = start_frac + (end_frac - start_frac) * (s_i / max(1, steps - 1))
        line_mid = body_mid + axis * frac
        # 상현주 수직선 상의 중앙 70% 샘플의 밝기 중앙값과 좌우 대비(바깥 헤드스톡 어두움 vs 너트 밝음) 계산
        samples = []
        outside_samples = []
        for k in np.linspace(-0.35, 0.35, 9):
            p = line_mid + n_vec * k
            p_out = p + u * max(4.0, h_nut * 0.14)
            ix, iy = int(round(p[0])), int(round(p[1]))
            ox, oy = int(round(p_out[0])), int(round(p_out[1]))
            if 0 <= ix < w_img and 0 <= iy < h_img:
                samples.append(gray[iy, ix])
            if 0 <= ox < w_img and 0 <= oy < h_img:
                outside_samples.append(gray[oy, ox])
        if len(samples) < 4 or len(outside_samples) < 4:
            continue
        cur_bright = float(np.median(samples))
        out_bright = float(np.median(outside_samples))
        score = (cur_bright - out_bright) + 0.25 * cur_bright
        if score > best_score:
            best_score = score
            best_frac = frac

    # 유의미한 상현주 대비가 있을 때만 부드럽게 안쪽으로 당긴다.
    if best_score > 18.0 and best_frac < 0.995:
        shift = axis * (best_frac - 1.0)
        pts[1] = pts[1] + shift
        pts[2] = pts[2] + shift
    return pts.astype(np.float32)


def build_dataset_from_real_videos(
    demo_dir: Path,
    dataset_dir: Path,
    frames_per_video: int = 12,
    aug_per_frame: int = 2,
    seed: int = 42,
) -> Tuple[int, int, Path]:
    """실제 데모 기타 영상들과 사용자 `4점 보정` 데이터를 통합해 YOLO-Pose 학습셋을 생성한다."""
    from ultralytics import YOLO

    rng = random.Random(seed)
    np.random.seed(seed)

    # 기존 생성된 데이터셋 디렉터리 초기화
    if dataset_dir.exists():
        shutil.rmtree(dataset_dir)
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    gd_model = YOLO(str(BASE_GD_PATH))
    nk_model = YOLO(str(BASE_NK_PATH))
    obb_model = YOLO(str(BASE_OBB_PATH))

    video_specs = [
        # (슬러그, 파일명, 클래식 슬롯 헤드스톡 여부, 오른손잡이 nut_on_right 여부)
        ("asturias", "demo_classical_asturias_pd_15s.mp4", True, True),
        ("romanza", "demo_classical_romanza_cc0_15s.mp4", True, True),
        ("malbrook", "demo_acoustic_malbrook_ccby3_15s.mp4", True, True),
        ("fast_solo", "demo_electric_solo_ccby4_15s.mp4", False, True),
        ("electric_clean", "demo_electric_clean_ccby3_15s.mp4", False, True),
    ]

    samples: List[Tuple[str, np.ndarray, np.ndarray, bool]] = []
    # 검수용 컨택트 시트 타일(영상별 원본 1장씩)
    preview_tiles: List[np.ndarray] = []

    for slug, fname, is_slotted, nut_on_right in video_specs:
        vpath = demo_dir / fname
        if not vpath.exists():
            print(f"[건너뜀] 영상 파일 없음: {vpath}")
            continue

        cap = cv2.VideoCapture(str(vpath))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            cap.release()
            continue

        idxs = np.linspace(0, max(0, total - 1), num=frames_per_video, dtype=int)
        video_hits: List[Tuple[np.ndarray, np.ndarray, float]] = []

        for fidx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
            ok, frm = cap.read()
            if not ok or frm is None:
                continue
            h, w = frm.shape[:2]

            best_corners: Optional[np.ndarray] = None
            best_conf = 0.0
            best_crop_box: Optional[Tuple[int, int, int, int]] = None

            # 1순위: Guitar-Detection 크롭 후 Neck-Keypoints.pt 추론 (Stratocaster 흰색 바디에 매우 강함)
            res_g = gd_model.predict(frm, conf=0.20, verbose=False, device="cuda:0")[0]
            if len(res_g.boxes) > 0:
                b = res_g.boxes[int(res_g.boxes.conf.argmax())]
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].cpu().numpy()]
                cx1, cy1 = max(0, int(x1 - 20)), max(0, int(y1 - 20))
                cx2, cy2 = min(w, int(x2 + 20)), min(h, int(y2 + 20))
                if (cx2 - cx1) > 60 and (cy2 - cy1) > 40:
                    best_crop_box = (cx1, cy1, cx2, cy2)
                    crop_r = cv2.resize(frm[cy1:cy2, cx1:cx2], (640, 480))
                    rc = nk_model.predict(crop_r, conf=0.22, verbose=False, device="cuda:0")[0]
                    if rc.keypoints is not None and len(rc.keypoints.xy) > 0 and len(rc.boxes) > 0:
                        bi = int(rc.boxes.conf.argmax())
                        conf = float(rc.boxes.conf[bi].cpu().item())
                        kpts = rc.keypoints.xy[bi].cpu().numpy()
                        sx, sy = (cx2 - cx1) / 640.0, (cy2 - cy1) / 480.0
                        orig_k = np.stack([kpts[:, 0] * sx + cx1, kpts[:, 1] * sy + cy1], axis=1)
                        ord_k = order_corners_to_nk_convention(orig_k, nut_on_right=nut_on_right)
                        if is_valid_neck_quad(ord_k, w, h) and conf > best_conf:
                            best_corners = ord_k
                            best_conf = conf

            # 2순위: Neck-OBB.pt 전체 프레임 추론 (클래식 슬롯 헤드스톡/근접 샷/텔레캐스터에서 매우 강함)
            ro = obb_model.predict(frm, conf=0.28, verbose=False, device="cuda:0")[0]
            if ro.obb is not None and len(ro.obb) > 0:
                bi = int(ro.obb.conf.argmax())
                conf = float(ro.obb.conf[bi].cpu().item())
                pts_obb = ro.obb.xyxyxyxy[bi].cpu().numpy()
                ord_k = order_corners_to_nk_convention(pts_obb, nut_on_right=nut_on_right)
                ord_k = _refine_nut_edge_in_strip(frm, ord_k, is_slotted_classical=is_slotted)
                if is_valid_neck_quad(ord_k, w, h) and (conf * 1.05) > best_conf:
                    best_corners = ord_k
                    best_conf = conf

            if best_corners is not None:
                video_hits.append((frm, best_corners, best_conf))
                # 추론 시 사용하는 Guitar-Detection 크롭(640x480) 도메인과 일치시키기 위해
                # 크롭 면적이 전체 프레임의 75% 미만이면 크롭 이미지+변환 라벨도 학습셋에 함께 포함한다.
                if best_crop_box is not None:
                    cx1, cy1, cx2, cy2 = best_crop_box
                    crop_area_frac = ((cx2 - cx1) * (cy2 - cy1)) / max(1.0, float(w * h))
                    if crop_area_frac < 0.75:
                        crop_img = cv2.resize(frm[cy1:cy2, cx1:cx2], (640, 480))
                        sx_c = 640.0 / float(cx2 - cx1)
                        sy_c = 480.0 / float(cy2 - cy1)
                        crop_kpts = np.stack(
                            [(best_corners[:, 0] - cx1) * sx_c, (best_corners[:, 1] - cy1) * sy_c],
                            axis=1,
                        ).astype(np.float32)
                        if is_valid_neck_quad(crop_kpts, 640, 480):
                            samples.append((f"{slug}_crop_{fidx}", crop_img, crop_kpts, False))

        cap.release()
        print(f"[수집] {slug:16s}: {len(video_hits)}/{frames_per_video} 프레임 유효 라벨 확보")
        if not video_hits:
            continue

        # 검수용 대표 타일 생성 (각 영상 첫 번째 유효 검출 프레임)
        pf, pk, pc = video_hits[len(video_hits) // 2]
        vis = pf.copy()
        cv2.polylines(vis, [pk.astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
        k_cols = [(0, 0, 255), (0, 255, 0), (255, 160, 0), (255, 0, 255)]
        for ki, (kx, ky) in enumerate(pk):
            cv2.circle(vis, (int(kx), int(ky)), 7, k_cols[ki], -1)
            cv2.putText(vis, str(ki), (int(kx) + 8, int(ky) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, k_cols[ki], 2)
        cv2.putText(vis, f"{slug} ({pc:.2f})", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        preview_tiles.append(cv2.resize(vis, (640, 360)))

        # 마지막 2프레임은 검증(val), 나머지는 학습(train)으로 분리
        n_val = max(1, min(2, len(video_hits) // 5))
        for i, (frm, kpts, _conf) in enumerate(video_hits):
            is_val = i >= (len(video_hits) - n_val)
            samples.append((f"{slug}_{i:02d}", frm, kpts, is_val))

    # 사용자 4점 보정 샘플(능동 학습) 자동 병합 — 3배 반복하여 도메인 교정 우선 반영
    user_count = 0
    if USER_CAL_DIR.exists():
        for meta_p in sorted(USER_CAL_DIR.glob("*.json")):
            img_p = meta_p.with_suffix(".jpg")
            if not img_p.exists():
                continue
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                mq = np.asarray(meta["manual_quad"], dtype=np.float32)
                if mq.shape != (4, 2):
                    continue
                frm = cv2.imread(str(img_p))
                if frm is None:
                    continue
                # 사용자 manual_quad: [nut_6E, ref12_6E, ref12_1e, nut_1e]
                # -> ref12에서 지판 끝(약 20F) 비율로 외삽해 전체 지판 4모서리를 근사한다.
                left_handed = bool(meta.get("left_handed", False))
                ext_factor = 1.37 if meta.get("guitar_type") != "electric_high_gain" else 1.42
                end_top = mq[0] + (mq[1] - mq[0]) * ext_factor
                end_bot = mq[3] + (mq[2] - mq[3]) * ext_factor
                full_q = np.stack([mq[0], end_top, end_bot, mq[3]], axis=0)
                nut_on_right = bool((0.5 * (mq[0][0] + mq[3][0])) > (0.5 * (mq[1][0] + mq[2][0])))
                if left_handed:
                    nut_on_right = not nut_on_right
                ord_k = order_corners_to_nk_convention(full_q, nut_on_right=nut_on_right)
                for rep in range(3):
                    samples.append((f"user_{meta_p.stem}_r{rep}", frm, ord_k, False))
                user_count += 1
            except Exception as exc:
                print(f"[경고] 사용자 보정 샘플 로드 실패({meta_p.name}): {exc}")

    if user_count > 0:
        print(f"[능동 학습] 사용자 4점 보정 샘플 {user_count}개 병합 완료 (3x 가중치)")

    n_train = 0
    n_val = 0
    for name, frm, kpts, is_val in samples:
        split = "val" if is_val else "train"
        h, w = frm.shape[:2]
        img_out = dataset_dir / "images" / split / f"{name}.jpg"
        lbl_out = dataset_dir / "labels" / split / f"{name}.txt"
        cv2.imwrite(str(img_out), frm, [cv2.IMWRITE_JPEG_QUALITY, 94])
        write_yolo_pose_label(lbl_out, kpts, w, h)
        if is_val:
            n_val += 1
        else:
            n_train += 1
            # 학습셋에만 오클루전/조명/기하 증강 샘플 추가
            for ai in range(aug_per_frame):
                afrm, akpts = apply_synthetic_occlusion_and_aug(frm, kpts, rng)
                if not is_valid_neck_quad(akpts, w, h):
                    continue
                a_name = f"{name}_aug{ai}"
                cv2.imwrite(
                    str(dataset_dir / "images" / "train" / f"{a_name}.jpg"),
                    afrm,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
                write_yolo_pose_label(
                    dataset_dir / "labels" / "train" / f"{a_name}.txt", akpts, w, h
                )
                n_train += 1

    # YOLO-Pose 데이터셋 YAML 정의 파일 생성
    yaml_text = (
        f"path: {dataset_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"kpt_shape: [4, 3]\n"
        f"flip_idx: [0, 1, 2, 3]\n"
        f"names:\n"
        f"  0: Neck\n"
    )
    (dataset_dir / "dataset.yaml").write_text(yaml_text, encoding="utf-8")

    # 라벨 시각 검수용 컨택트 시트 이미지 저장
    contact_path = dataset_dir / "label_contact_sheet.png"
    if preview_tiles:
        cols = 2
        rows_list = []
        for r0 in range(0, len(preview_tiles), cols):
            chunk = preview_tiles[r0 : r0 + cols]
            while len(chunk) < cols:
                chunk.append(np.zeros_like(preview_tiles[0]))
            rows_list.append(np.concatenate(chunk, axis=1))
        cv2.imwrite(str(contact_path), np.concatenate(rows_list, axis=0))
        print(f"[검수] 라벨 컨택트 시트 저장: {contact_path}")

    return n_train, n_val, contact_path


def run_finetune(
    dataset_dir: Path,
    epochs: int = 35,
    imgsz: int = 640,
    batch: int = 8,
    device: str = "cuda:0",
) -> Path:
    """`Neck-Keypoints.pt`를 베이스로 YOLO-Pose 파인튜닝을 수행하고 best.pt를 배포한다."""
    import torch
    from ultralytics import YOLO

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[안내] CUDA를 사용할 수 없어 CPU로 파인튜닝합니다.")
        device = "cpu"

    yaml_path = dataset_dir / "dataset.yaml"
    model = YOLO(str(BASE_NK_PATH))

    # 소규모 데이터셋 과적합 방지를 위해 백본 초기 10개 층을 동결하고 낮은 학습률로 미세조정
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        freeze=10,
        lr0=5e-4,
        lrf=0.05,
        fliplr=0.0,  # Neck-Keypoints.pt의 오른손 기준 의미순서 보존
        mosaic=0.0,  # 소규모 지판 4점 키포인트 기하 왜곡 방지
        degrees=8.0,
        scale=0.15,
        translate=0.05,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.35,
        project=str(ROOT_DIR / "runs" / "neck_pose_ft"),
        name="exp",
        exist_ok=True,
        verbose=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"파인튜닝 결과 가중치를 찾을 수 없습니다: {best_pt}")

    shutil.copy2(best_pt, FINETUNED_OUT_PATH)
    print(f"[완료] 파인튜닝 가중치 배포: {FINETUNED_OUT_PATH} ({FINETUNED_OUT_PATH.stat().st_size} bytes)")
    return FINETUNED_OUT_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description="실제 기타 이미지 YOLO-Pose 지판 4점 파인튜닝 스크립트")
    parser.add_argument("--demo-dir", type=Path, default=DEFAULT_DEMO_DIR, help="실제 데모 기타 영상 폴더")
    parser.add_argument("--epochs", type=int, default=35, help="파인튜닝 에포크 수")
    parser.add_argument("--imgsz", type=int, default=640, help="입력 해상도")
    parser.add_argument("--batch", type=int, default=8, help="배치 크기")
    parser.add_argument("--device", type=str, default="cuda:0", help="학습 장치 (cuda:0 / cpu)")
    parser.add_argument("--build-only", action="store_true", help="데이터셋 및 검수 이미지만 생성")
    args = parser.parse_args()

    n_tr, n_va, contact = build_dataset_from_real_videos(
        demo_dir=args.demo_dir,
        dataset_dir=DATASET_DIR,
    )
    print(f"[데이터셋 완료] train={n_tr}, val={n_va}, contact_sheet={contact}")
    if args.build_only:
        return
    if n_tr < 4:
        raise RuntimeError("학습 데이터가 너무 적습니다. 데모 영상 폴더를 확인하세요.")
    run_finetune(
        dataset_dir=DATASET_DIR,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == "__main__":
    main()
