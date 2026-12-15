import os
import json
import math
import time
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 제공된 평가 스크립트 임포트
# ==============================================================================
# 내장 평가 유틸리티 (Self-contained E1a/E1b Synthetic Pair & Scoring)
# ==============================================================================
FACTORS = (1.5, 2.0, 3.0)
ANGLES = (15, 30, 90)


def downscaled_copy(gray, factor):
    h, w = gray.shape[:2]
    nw, nh = int(round(w / factor)), int(round(h / factor))
    small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    sx, sy = nw / w, nh / h
    T = np.array([[sx, 0.0, 0.5 * sx - 0.5],
                  [0.0, sy, 0.5 * sy - 0.5],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return small, T


def rotated_copy(gray, degrees):
    h, w = gray.shape[:2]
    A = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), degrees, 1.0)
    rotated = cv2.warpAffine(gray, A, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    T = np.vstack([A, [0.0, 0.0, 1.0]])
    return rotated, T


def correct_matches(xy_a, xy_b, matches, T, tol=2.0):
    matches = np.asarray(matches, dtype=int).reshape(-1, 2)
    if len(matches) == 0:
        return np.zeros(0, dtype=bool)
    p = np.asarray(xy_a, dtype=np.float64)[matches[:, 0]]
    q = (np.c_[p, np.ones(len(p))] @ np.asarray(T, dtype=np.float64).T)
    q = q[:, :2] / q[:, 2:3]
    return np.linalg.norm(q - np.asarray(xy_b, dtype=np.float64)[matches[:, 1]], axis=1) < tol


# ==============================================================================
# 0. 핵심 알고리즘 모듈 (Core Vision Algorithms - Pure NumPy Implementation)
# ==============================================================================
def im2pix(path):
    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image.astype(np.float32)


def gaussian(sigm):
    kernel_size = 2 * math.ceil(3 * sigm) + 1
    center = kernel_size // 2
    x = np.arange(kernel_size) - center
    kernel = np.exp(-(x ** 2) / (2 * sigm ** 2))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float32)


def conv_x(image, kernel):
    h, w = image.shape
    center = len(kernel) // 2
    result = np.zeros((h, w), dtype=np.float32)
    for k in range(len(kernel)):
        shift = k - center
        if shift < 0:
            result[:, :w + shift] += image[:, -shift:] * kernel[k]
        elif shift > 0:
            result[:, shift:] += image[:, :w - shift] * kernel[k]
        else:
            result += image * kernel[k]
    return result


def conv_y(image, kernel):
    h, w = image.shape
    center = len(kernel) // 2
    result = np.zeros((h, w), dtype=np.float32)
    for k in range(len(kernel)):
        shift = k - center
        if shift < 0:
            result[:h + shift, :] += image[-shift:, :] * kernel[k]
        elif shift > 0:
            result[shift:, :] += image[:h - shift, :] * kernel[k]
        else:
            result += image * kernel[k]
    return result


def gaussian_blur(image, sigm):
    kernel = gaussian(sigm)
    temp = conv_x(image, kernel)
    return conv_y(temp, kernel)


def gaussian_image(image, sigm=1.6, num_octaves=4):
    octave_images = []
    k = 2 ** (1 / 3)
    current_image = gaussian_blur(image, sigm)

    for _ in range(num_octaves):
        gaussian_images = [current_image]
        prev_sigma = sigm
        for i in range(1, 6):
            current_sigma = sigm * (k ** i)
            additional_sigma = math.sqrt(current_sigma ** 2 - prev_sigma ** 2)
            current_image = gaussian_blur(current_image, additional_sigma)
            gaussian_images.append(current_image)
            prev_sigma = current_sigma
        octave_images.append(gaussian_images)
        current_image = gaussian_images[3][::2, ::2]

    return octave_images


def dog_image(octave_images):
    octave_dogs = []
    for gaussian_images in octave_images:
        dog_images = [gaussian_images[i + 1] - gaussian_images[i] for i in range(5)]
        octave_dogs.append(dog_images)
    return octave_dogs


def find_keypoints(octave_dogs, contrast_threshold=5.0):
    keypoints = []
    for octave, dog_images in enumerate(octave_dogs):
        h, w = dog_images[0].shape
        for s in range(1, len(dog_images) - 1):
            center = dog_images[s][1:-1, 1:-1]
            neighbor_max = np.full(center.shape, -np.inf, dtype=np.float32)
            neighbor_min = np.full(center.shape, np.inf, dtype=np.float32)

            for ds in range(-1, 2):
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if ds == 0 and dy == 0 and dx == 0:
                            continue
                        neighbor = dog_images[s + ds][1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
                        neighbor_max = np.maximum(neighbor_max, neighbor)
                        neighbor_min = np.minimum(neighbor_min, neighbor)

            is_max = (center > neighbor_max) & (center > contrast_threshold)
            is_min = (center < neighbor_min) & (center < -contrast_threshold)
            ys, xs = np.where(is_max | is_min)

            for y, x in zip(ys, xs):
                keypoints.append((x + 1, y + 1, s, octave, center[y, x]))
    return keypoints


def harris_matrix(octave_images, octave_keypoints, sigma=1.0, k=0.04):
    harris_results = []
    derivative = np.array([-1, 0, 1], dtype=np.float32)
    smoothing = np.array([1, 2, 1], dtype=np.float32)

    for octave, gaussian_images in enumerate(octave_images):
        current_keypoints = [kp for kp in octave_keypoints if kp[3] == octave]
        for s in range(1, 4):
            scale_keypoints = [kp for kp in current_keypoints if kp[2] == s]
            if len(scale_keypoints) == 0:
                continue

            image = gaussian_images[s + 1]
            Ix = conv_y(conv_x(image, derivative), smoothing) / 8.0
            Iy = conv_x(conv_y(image, derivative), smoothing) / 8.0

            A = gaussian_blur(Ix * Ix, sigma)
            B = gaussian_blur(Ix * Iy, sigma)
            C = gaussian_blur(Iy * Iy, sigma)
            h, w = image.shape

            for x, y, s, octave, dog_response in scale_keypoints:
                if x < 0 or x >= w or y < 0 or y >= h:
                    continue
                a, b, c = A[y, x], B[y, x], C[y, x]
                M = np.array([[a, b], [b, c]], dtype=np.float32)
                R = (a * c - b * b) - k * (a + c) ** 2
                harris_results.append((x, y, s, octave, dog_response, M, R))

    return harris_results


def filter_keypoints(harris_results, threshold_ratio=0.01):
    positive_responses = [result[6] for result in harris_results if result[6] > 0]
    if len(positive_responses) == 0:
        return []
    max_response = max(positive_responses)
    threshold = max_response * threshold_ratio

    filtered_keypoints = []
    for x, y, s, octave, dog_response, M, R in harris_results:
        if R > threshold:
            filtered_keypoints.append((x, y, s, octave, dog_response))
    return filtered_keypoints


def detect_harris_keypoints(image, sigma=1.5, k=0.04, threshold_ratio=0.01, nms_radius=5):
    derivative = np.array([-1, 0, 1], dtype=np.float32)
    smoothing = np.array([1, 2, 1], dtype=np.float32)

    Ix = conv_y(conv_x(image, derivative), smoothing) / 8.0
    Iy = conv_x(conv_y(image, derivative), smoothing) / 8.0

    A = gaussian_blur(Ix * Ix, sigma)
    B = gaussian_blur(Ix * Iy, sigma)
    C = gaussian_blur(Iy * Iy, sigma)

    R = (A * C - B * B) - k * (A + C) ** 2
    max_R = np.max(R)
    if max_R <= 0:
        return []

    thresh = max_R * threshold_ratio
    h, w = R.shape
    keypoints = []

    for y in range(nms_radius, h - nms_radius):
        for x in range(nms_radius, w - nms_radius):
            val = R[y, x]
            if val > thresh:
                patch = R[y - nms_radius:y + nms_radius + 1, x - nms_radius:x + nms_radius + 1]
                if val == np.max(patch):
                    keypoints.append((x, y, 1, 0, float(val)))
    return keypoints


def compute_octave_gradients(octave_images):
    octave_grads = []
    for gaussian_images in octave_images:
        scale_grads = []
        for img in gaussian_images:
            dx = np.zeros_like(img, dtype=np.float32)
            dy = np.zeros_like(img, dtype=np.float32)
            dx[:, 1:-1] = (img[:, 2:] - img[:, :-2]) * 0.5
            dy[1:-1, :] = (img[2:, :] - img[:-2, :]) * 0.5
            mag = np.sqrt(dx ** 2 + dy ** 2)
            ang = np.degrees(np.arctan2(dy, dx)) % 360.0
            scale_grads.append((mag, ang))
        octave_grads.append(scale_grads)
    return octave_grads


def assign_orientations(octave_grads, keypoints, sigm=1.6, multi_orientation=False):
    k = 2 ** (1 / 3)
    num_bins = 36
    bin_width = 360.0 / num_bins
    oriented_keypoints = []

    for x, y, s, octave, response in keypoints:
        mag_img, ang_img = octave_grads[octave][s]
        h, w = mag_img.shape

        scale = sigm * (k ** s)
        sigma_orient = 1.5 * scale
        radius = int(round(3 * sigma_orient))

        if x - radius < 0 or x + radius >= w or y - radius < 0 or y + radius >= h:
            continue

        patch_mag = mag_img[y - radius:y + radius + 1, x - radius:x + radius + 1]
        patch_ang = ang_img[y - radius:y + radius + 1, x - radius:x + radius + 1]

        grid = np.arange(-radius, radius + 1, dtype=np.float32)
        gx, gy = np.meshgrid(grid, grid)
        gauss_weight = np.exp(-(gx ** 2 + gy ** 2) / (2 * sigma_orient ** 2))

        weights = patch_mag * gauss_weight
        bins = np.floor(patch_ang / bin_width).astype(np.int32) % num_bins
        hist = np.bincount(bins.ravel(), weights=weights.ravel(), minlength=num_bins)

        max_val = np.max(hist)
        if max_val == 0:
            continue

        if not multi_orientation:
            best_bin = int(np.argmax(hist))
            angle = (best_bin + 0.5) * bin_width
            oriented_keypoints.append((x, y, s, octave, response, angle))
        else:
            for b in range(num_bins):
                prev_b = (b - 1) % num_bins
                next_b = (b + 1) % num_bins
                if hist[b] > hist[prev_b] and hist[b] > hist[next_b] and hist[b] >= 0.8 * max_val:
                    denom = hist[prev_b] - 2 * hist[b] + hist[next_b]
                    offset = 0.5 * (hist[prev_b] - hist[next_b]) / denom if denom != 0 else 0.0
                    angle = ((b + 0.5 + offset) * bin_width) % 360.0
                    oriented_keypoints.append((x, y, s, octave, response, angle))

    return oriented_keypoints


def compute_sift_descriptors(octave_images, keypoints, sigm=1.6,
                             multi_orientation=False, clip_norm=False,
                             spatial_sigma=8.0, root_sift=False):
    octave_grads = compute_octave_gradients(octave_images)
    oriented_kps = assign_orientations(octave_grads, keypoints, sigm, multi_orientation)

    k = 2 ** (1 / 3)
    valid_keypoints = []
    descriptors = []

    grid_1d = np.arange(-7.5, 8.0, 1.0, dtype=np.float32)
    sample_x, sample_y = np.meshgrid(grid_1d, grid_1d)
    window_weight = np.exp(-(sample_x ** 2 + sample_y ** 2) / (2 * (spatial_sigma ** 2)))

    for x, y, s, octave, response, angle in oriented_kps:
        mag_img, ang_img = octave_grads[octave][s]
        h, w = mag_img.shape

        scale = sigm * (k ** s)
        step = scale / 1.6

        theta = np.radians(angle)
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        rot_x = x + step * (cos_t * sample_x - sin_t * sample_y)
        rot_y = y + step * (sin_t * sample_x + cos_t * sample_y)

        x0 = np.floor(rot_x).astype(np.int32)
        y0 = np.floor(rot_y).astype(np.int32)
        x1 = x0 + 1
        y1 = y0 + 1

        if np.min(x0) < 0 or np.max(x1) >= w or np.min(y0) < 0 or np.max(y1) >= h:
            continue

        wx = rot_x - x0
        wy = rot_y - y0

        mag_interp = (
            (1 - wx) * (1 - wy) * mag_img[y0, x0] +
            wx * (1 - wy) * mag_img[y0, x1] +
            (1 - wx) * wy * mag_img[y1, x0] +
            wx * wy * mag_img[y1, x1]
        )

        nearest_x = np.round(rot_x).astype(np.int32)
        nearest_y = np.round(rot_y).astype(np.int32)
        rel_ang = (ang_img[nearest_y, nearest_x] - angle) % 360.0

        weighted_mag = mag_interp * window_weight

        desc = np.zeros((4, 4, 8), dtype=np.float32)
        bin_idx = np.floor(rel_ang / 45.0).astype(np.int32) % 8

        for cell_r in range(4):
            for cell_c in range(4):
                r_start, r_end = cell_r * 4, (cell_r + 1) * 4
                c_start, c_end = cell_c * 4, (cell_c + 1) * 4
                cell_bins = bin_idx[r_start:r_end, c_start:c_end].ravel()
                cell_weights = weighted_mag[r_start:r_end, c_start:c_end].ravel()
                desc[cell_r, cell_c] = np.bincount(cell_bins, weights=cell_weights, minlength=8)

        desc_vec = desc.ravel()
        norm = np.linalg.norm(desc_vec)
        if norm < 1e-6:
            continue
        desc_vec = desc_vec / norm

        if clip_norm:
            desc_vec = np.minimum(desc_vec, 0.2)
            norm2 = np.linalg.norm(desc_vec)
            if norm2 < 1e-6:
                continue
            desc_vec = desc_vec / norm2

        if root_sift:
            l1 = np.sum(np.abs(desc_vec)) + 1e-10
            desc_vec = np.sqrt(desc_vec / l1)

        scale_factor = 2 ** octave
        orig_x = x * scale_factor
        orig_y = y * scale_factor

        valid_keypoints.append((orig_x, orig_y, scale * scale_factor, octave, angle))
        descriptors.append(desc_vec)

    if len(descriptors) == 0:
        return [], np.empty((0, 128), dtype=np.float32)

    return valid_keypoints, np.array(descriptors, dtype=np.float32)


def match_descriptors_ratio_test(desc1, desc2, ratio_thresh=0.75):
    sq_norm1 = np.sum(desc1 ** 2, axis=1, keepdims=True)
    sq_norm2 = np.sum(desc2 ** 2, axis=1, keepdims=True).T
    dist_sq = np.maximum(sq_norm1 + sq_norm2 - 2.0 * np.dot(desc1, desc2.T), 0.0)
    dists = np.sqrt(dist_sq)

    sorted_indices = np.argsort(dists, axis=1)
    best_idx = sorted_indices[:, 0]
    second_idx = sorted_indices[:, 1]

    row_indices = np.arange(desc1.shape[0])
    d1 = dists[row_indices, best_idx]
    d2 = dists[row_indices, second_idx]

    valid_mask = d1 < ratio_thresh * (d2 + 1e-10)
    return np.column_stack((row_indices[valid_mask], best_idx[valid_mask]))


def bilinear_interpolate(img, x, y):
    h, w = img.shape[:2]
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)

    x0_c = np.clip(x0, 0, w - 1)
    x1_c = np.clip(x1, 0, w - 1)
    y0_c = np.clip(y0, 0, h - 1)
    y1_c = np.clip(y1, 0, h - 1)

    wx = (x - x0)[..., None]
    wy = (y - y0)[..., None]

    Ia = img[y0_c, x0_c].astype(np.float32)
    Ib = img[y0_c, x1_c].astype(np.float32)
    Ic = img[y1_c, x0_c].astype(np.float32)
    Id = img[y1_c, x1_c].astype(np.float32)

    interp = (
        (1.0 - wx) * (1.0 - wy) * Ia +
        wx * (1.0 - wy) * Ib +
        (1.0 - wx) * wy * Ic +
        wx * wy * Id
    )
    return interp, valid


# ==============================================================================
# 1. 단계별 단일 진입점 함수 (제출 규정: "One function per stage")
# ==============================================================================
def stage_detect_and_describe(gray, detector="sift", multi_orientation=True, clip_norm=True,
                              spatial_sigma=8.0, root_sift=False):
    """[Stage 1 & 2] 특징점 검출 및 128차원 디스크립터 추출"""
    if detector == "harris":
        octave_images = gaussian_image(gray, sigm=1.6, num_octaves=1)
        kps_raw = detect_harris_keypoints(gray, sigma=1.5, k=0.04, threshold_ratio=0.01, nms_radius=5)
        kps, desc = compute_sift_descriptors(
            octave_images, kps_raw, sigm=1.6,
            multi_orientation=multi_orientation, clip_norm=clip_norm,
            spatial_sigma=spatial_sigma, root_sift=root_sift
        )
    else:
        octave_images = gaussian_image(gray, sigm=1.6, num_octaves=3)
        octave_dogs = dog_image(octave_images)
        kps_raw = find_keypoints(octave_dogs, contrast_threshold=2.0)
        harris_res = harris_matrix(octave_images, kps_raw, sigma=1.0)
        filtered = filter_keypoints(harris_res, threshold_ratio=0.001)
        kps, desc = compute_sift_descriptors(
            octave_images, filtered, sigm=1.6,
            multi_orientation=multi_orientation, clip_norm=clip_norm,
            spatial_sigma=spatial_sigma, root_sift=root_sift
        )
    xy = np.array([[kp[0], kp[1]] for kp in kps], dtype=np.float64) if len(kps) > 0 else np.empty((0, 2))
    return kps, xy, desc

def stage_match_features(desc1, desc2, ratio_thresh=0.75):
    """[Stage 3] Ratio Test 기반 특징점 매칭"""
    if len(desc1) < 2 or len(desc2) < 2:
        return np.empty((0, 2), dtype=int)
    return match_descriptors_ratio_test(desc1, desc2, ratio_thresh=ratio_thresh)


def dlt_with_options(src_pts, dst_pts, normalize=True):
    """[Stage 4 Helper] Hartley 정규화 On/Off 선택 가능한 DLT 호모그래피 추정"""
    n = len(src_pts)
    if normalize:
        c_src = np.mean(src_pts, axis=0)
        s_src = np.sqrt(2.0) / (np.mean(np.linalg.norm(src_pts - c_src, axis=1)) + 1e-10)
        T_src = np.array([[s_src, 0, -s_src * c_src[0]], [0, s_src, -s_src * c_src[1]], [0, 0, 1]])

        c_dst = np.mean(dst_pts, axis=0)
        s_dst = np.sqrt(2.0) / (np.mean(np.linalg.norm(dst_pts - c_dst, axis=1)) + 1e-10)
        T_dst = np.array([[s_dst, 0, -s_dst * c_dst[0]], [0, s_dst, -s_dst * c_dst[1]], [0, 0, 1]])

        p1 = (T_src @ np.column_stack((src_pts, np.ones(n))).T).T[:, :2]
        p2 = (T_dst @ np.column_stack((dst_pts, np.ones(n))).T).T[:, :2]
    else:
        T_src = np.eye(3)
        T_dst = np.eye(3)
        p1, p2 = src_pts, dst_pts

    A = np.zeros((2 * n, 9), dtype=np.float64)
    for i in range(n):
        x, y = p1[i]
        u, v = p2[i]
        A[2 * i] = [-x, -y, -1, 0, 0, 0, u * x, u * y, u]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, v * x, v * y, v]

    _, _, Vt = np.linalg.svd(A)
    H_norm = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_norm @ T_src
    return H / (H[2, 2] + 1e-10)


def stage_estimate_homography(kp1, kp2, matches, num_iters=2000, reproj_thresh=4.0,
                              normalize=True, refit=True, seed=42):
    """[Stage 4] RANSAC 기반 호모그래피 추정 및 최소자승 Refit"""
    rng = np.random.default_rng(seed)
    pts1 = np.array([[kp1[m[0]][0], kp1[m[0]][1]] for m in matches], dtype=np.float64)
    pts2 = np.array([[kp2[m[1]][0], kp2[m[1]][1]] for m in matches], dtype=np.float64)
    n_matches = len(matches)
    if n_matches < 4:
        return np.eye(3), np.zeros(n_matches, dtype=bool), 0

    pts1_h = np.column_stack((pts1, np.ones(n_matches)))
    best_H = np.eye(3)
    best_inliers = np.zeros(n_matches, dtype=bool)
    max_inliers = 0
    best_iter = 0

    for it in range(1, num_iters + 1):
        idx = rng.choice(n_matches, size=4, replace=False)
        H_cand = dlt_with_options(pts1[idx], pts2[idx], normalize=normalize)
        proj = (H_cand @ pts1_h.T).T
        z = proj[:, 2:3]
        if np.any(np.abs(z) < 1e-8):
            continue
        err = np.linalg.norm(proj[:, :2] / z - pts2, axis=1)
        inl = err < reproj_thresh
        cnt = int(np.sum(inl))
        if cnt > max_inliers:
            max_inliers = cnt
            best_inliers = inl
            best_H = H_cand
            best_iter = it

    if refit and max_inliers >= 4:
        best_H = dlt_with_options(pts1[best_inliers], pts2[best_inliers], normalize=normalize)

    return best_H, best_inliers, best_iter


def stage_chain_homographies(pairwise_H, ref_idx=1):
    """[Stage 5] 기준 프레임(ref_idx) 좌표계로 호모그래피 체이닝"""
    n_imgs = len(pairwise_H) + 1
    H_list = [None] * n_imgs
    H_list[ref_idx] = np.eye(3, dtype=np.float64)

    for i in range(ref_idx - 1, -1, -1):
        H_list[i] = H_list[i + 1] @ pairwise_H[i]

    for i in range(ref_idx + 1, n_imgs):
        H_prev = pairwise_H[i - 1]
        if H_prev is None or np.abs(np.linalg.det(H_prev)) < 1e-8:
            print(f"[Warn] Pair {i-1}-{i} 역행렬 계산 불가 (Singular Matrix) -> 단위행렬 대체")
            H_list[i] = H_list[i - 1].copy()
        else:
            H_list[i] = H_list[i - 1] @ np.linalg.inv(H_prev)
    return H_list


def make_band_feather_weight(h, w, band_width=50):
    """[Stage 6 Helper] 테두리에서 band_width 픽셀 구간만 0->1 선형 증가하는 가중치 맵"""
    if band_width <= 0:
        return np.ones((h, w), dtype=np.float32)
    y_dist = np.minimum(np.arange(h), np.arange(h)[::-1]).astype(np.float32)
    x_dist = np.minimum(np.arange(w), np.arange(w)[::-1]).astype(np.float32)
    wy = np.clip(y_dist / float(band_width), 0.0, 1.0)
    wx = np.clip(x_dist / float(band_width), 0.0, 1.0)
    return np.outer(wy, wx) + 1e-5


def stage_warp_and_blend(imgs, H_list, interp="bilinear", band_width=50):
    """[Stage 6 & 7] 역방향 워핑(Nearest/Bilinear) 및 밴드 폭 기반 페더링 블렌딩"""
    all_x, all_y = [], []
    for img, H in zip(imgs, H_list):
        h, w = img.shape[:2]
        corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], dtype=np.float64).T
        wc = H @ corners
        wc /= (wc[2:3, :] + 1e-10)
        all_x.append(wc[0])
        all_y.append(wc[1])

    min_x, max_x = int(np.floor(np.min(all_x))), int(np.ceil(np.max(all_x)))
    min_y, max_y = int(np.floor(np.min(all_y))), int(np.ceil(np.max(all_y)))
    out_w, out_h = max_x - min_x + 1, max_y - min_y + 1

    if out_w > 4000 or out_h > 2500:
        print(f"[Warn] 캔버스 크기 과다 ({out_w}x{out_h}) -> 안전 범위로 클리핑")
        min_x = max(min_x, -1000)
        max_x = min(max_x, 3000)
        min_y = max(min_y, -500)
        max_y = min(max_y, 2000)
        out_w, out_h = max_x - min_x + 1, max_y - min_y + 1

    gx, gy = np.meshgrid(np.arange(min_x, max_x + 1, dtype=np.float64),
                         np.arange(min_y, max_y + 1, dtype=np.float64))
    canvas_coords = np.stack([gx.ravel(), gy.ravel(), np.ones(out_h * out_w)], axis=0)

    acc_img = np.zeros((out_h, out_w, 3), dtype=np.float32)
    acc_weight = np.zeros((out_h, out_w), dtype=np.float32)

    for img, H in zip(imgs, H_list):
        h, w = img.shape[:2]
        src = np.linalg.inv(H) @ canvas_coords
        z = src[2]
        finite_mask = np.abs(z) > 1e-6
        sx = np.where(finite_mask, src[0] / np.where(finite_mask, z, 1.0), -1.0)
        sy = np.where(finite_mask, src[1] / np.where(finite_mask, z, 1.0), -1.0)

        if interp == "nearest":
            ix = np.round(sx).astype(np.int32)
            iy = np.round(sy).astype(np.int32)
            valid = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            warped = np.zeros((out_h * out_w, 3), dtype=np.float32)
            warped[valid] = img[iy[valid], ix[valid]].astype(np.float32)
            warped = warped.reshape(out_h, out_w, 3)
            mask = valid.reshape(out_h, out_w)
        else:
            w_flat, v_flat = bilinear_interpolate(img, sx, sy)
            warped = w_flat.reshape(out_h, out_w, 3)
            mask = v_flat.reshape(out_h, out_w)

        if band_width <= 0:
            acc_img[mask] = warped[mask]
            acc_weight[mask] = 1.0
        else:
            w_map = make_band_feather_weight(h, w, band_width=band_width)
            wf, _ = bilinear_interpolate(w_map[..., None], sx, sy)
            weight = np.where(mask, wf.reshape(out_h, out_w), 0.0)
            acc_img += warped * weight[..., None]
            acc_weight += weight

    valid_any = acc_weight > 0
    pano = np.zeros((out_h, out_w, 3), dtype=np.float32)
    pano[valid_any] = acc_img[valid_any] / acc_weight[valid_any, None]
    return np.clip(pano, 0, 255).astype(np.uint8)


# ==============================================================================
# 2. 실험 실행기 (E1a ~ E9)
# ==============================================================================
def load_frames(folder, filenames):
    grays, rgbs = [], []
    for fn in filenames:
        p = os.path.join(folder, fn)
        grays.append(im2pix(p))
        bgr = cv2.imread(p)
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return grays, rgbs


def run_e1(grays, out_dir):
    """
    E1a: 고정 스케일 Harris vs SIFT 검출기 (동일 최종 디스크립터 사용, 인접 프레임 + 1.5x/2x/3x 축소)
    E1b: 강의 기본 디스크립터(Base) -> 1개씩 순차 추가 -> 최종본에서 1개씩 제거 -> 실패 시도 보고
    """
    print("\n=== [E1a] Detector Comparison (Harris vs SIFT with Final Descriptor) ===")
    res = {"E1a": {}, "E1b": {}}

    scale_transforms = [(f"scale_{f}x", downscaled_copy(grays[1], f)) for f in FACTORS]
    all_transforms = scale_transforms + [(f"rot_{a}deg", rotated_copy(grays[1], a)) for a in ANGLES]

    # 1. E1a: Harris vs SIFT (둘 다 최종 디스크립터 multi_orientation=True, clip_norm=True 동일 적용)
    for det_name, det_type in [("Harris_FinalDesc", "harris"), ("SIFT_FinalDesc", "sift")]:
        res["E1a"][det_name] = {}

        # (1) 인접 프레임 간 매칭 (0-1, 1-2, 2-3)
        adj_feats = [stage_detect_and_describe(g, det_type, True, True) for g in grays]
        for i in range(len(grays) - 1):
            kp1, _, d1 = adj_feats[i]
            kp2, _, d2 = adj_feats[i + 1]
            m = stage_match_features(d1, d2, ratio_thresh=0.75)
            _, inl, _ = stage_estimate_homography(kp1, kp2, m, num_iters=2000, reproj_thresh=4.0)
            c_cnt = int(np.sum(inl))
            prec = float(np.mean(inl)) if len(m) > 0 else 0.0
            res["E1a"][det_name][f"adj_{i}-{i+1}"] = {
                "total_matches": int(len(m)),
                "correct_matches": c_cnt,
                "precision": round(prec, 4)
            }
            print(f"[E1a] {det_name:16s} | adj_{i}-{i+1}   -> inliers: {c_cnt:4d} / {len(m):4d} ({prec:.2%})")

        # (2) 다운스케일 복사본 (1.5x, 2.0x, 3.0x)
        _, xy_a, desc_a = adj_feats[1]
        for t_name, (copy_img, T) in scale_transforms:
            _, xy_b, desc_b = stage_detect_and_describe(copy_img, det_type, True, True)
            m = stage_match_features(desc_a, desc_b, ratio_thresh=0.75)
            ok = correct_matches(xy_a, xy_b, m, T, tol=2.0)
            c_cnt = int(ok.sum())
            prec = float(ok.mean()) if len(ok) > 0 else 0.0
            res["E1a"][det_name][t_name] = {
                "total_matches": int(len(ok)),
                "correct_matches": c_cnt,
                "precision": round(prec, 4)
            }
            print(f"[E1a] {det_name:16s} | {t_name:10s} -> correct: {c_cnt:4d} / {len(ok):4d} ({prec:.2%})")

    # 2. E1b: 강의 기본 버전 -> 1개씩 순차 추가 -> 최종본에서 1개씩 제거 -> 효과 없는 시도
    print("\n=== [E1b] SIFT Descriptor Incremental Addition & Leave-One-Out Ablation ===")
    e1b_configs = [
        # (설정명, multi_orientation, clip_norm, spatial_sigma, root_sift)
        ("0_Lecture_Base", False, False, 8.0, False),
        ("1_Add_MultiOrient", True, False, 8.0, False),
        ("2_Final_Add_ClipNorm", True, True, 8.0, False),
        ("3_Ablation_No_MultiOrient", False, True, 8.0, False),
        ("4_Ablation_No_ClipNorm", True, False, 8.0, False),
        ("5_DidNotHelp_Sigma4", True, True, 4.0, False),
        ("6_DidNotHelp_RootSIFT", True, True, 8.0, True),
    ]

    for cfg_name, mo, cn, s_sig, r_sift in e1b_configs:
        _, xy_a, desc_a = stage_detect_and_describe(grays[1], "sift", mo, cn, s_sig, r_sift)
        res["E1b"][cfg_name] = {}
        for t_name, (copy_img, T) in all_transforms:
            _, xy_b, desc_b = stage_detect_and_describe(copy_img, "sift", mo, cn, s_sig, r_sift)
            m = stage_match_features(desc_a, desc_b, ratio_thresh=0.75)
            ok = correct_matches(xy_a, xy_b, m, T, tol=2.0)
            c_cnt = int(ok.sum())
            prec = float(ok.mean()) if len(ok) > 0 else 0.0
            res["E1b"][cfg_name][t_name] = {
                "total_matches": int(len(ok)),
                "correct_matches": c_cnt,
                "precision": round(prec, 4)
            }
            print(f"[E1b] {cfg_name:26s} | {t_name:10s} -> correct: {c_cnt:4d} / {len(ok):4d} ({prec:.2%})")

    return res


def run_e2(kps, descs):
    """E2: Ratio Test 임계값 변화 (off, 0.6, 0.75, 0.9)"""
    print("\n=== [E2] Ratio Test Threshold Sweep ===")
    res = {}
    configs = [("off", 1.01), ("0.6", 0.6), ("0.75", 0.75), ("0.9", 0.9)]
    for label, r in configs:
        m = stage_match_features(descs[0], descs[1], ratio_thresh=r)
        _, inl, iters = stage_estimate_homography(kps[0], kps[1], m)
        inlier_ratio = float(np.mean(inl)) if len(inl) > 0 else 0.0
        # 99% 신뢰도 기준 이론적 필요 RANSAC 반복 횟수 N = log(1 - 0.99) / log(1 - w^4)
        if inlier_ratio >= 0.9999:
            theo_iters = 1
        elif inlier_ratio > 0.0:
            denom = np.log(max(1e-12, 1.0 - (inlier_ratio ** 4)))
            theo_iters = int(np.ceil(np.log(0.01) / denom))
        else:
            theo_iters = -1
        res[label] = {
            "matches": int(len(m)),
            "inliers": int(np.sum(inl)),
            "inlier_ratio": round(inlier_ratio, 4),
            "best_iter": int(iters),
            "theoretical_iters_99pct": theo_iters
        }
        print(
            f"ratio={label:>4s} -> matches={len(m):4d}, inliers={np.sum(inl):4d} "
            f"({inlier_ratio:.2%}), best_iter={iters}, theo_N={theo_iters}"
        )
    return res


def run_e3(kps, descs, checkpoint_path):
    """E3: 정규화 유무 x Refit 유무 (4가지 조합) 재투영 오차 비교"""
    print("\n=== [E3] Homography Estimation Variants (Checkpoints Reprojection Error) ===")
    with open(checkpoint_path, "r", encoding="utf-8") as f:
        ckpts = json.load(f)

    matches_list = [stage_match_features(descs[i], descs[i + 1], 0.75) for i in range(3)]
    variants = [
        ("NoNorm_4ptOnly", False, False),
        ("NoNorm_Refit", False, True),
        ("Norm_4ptOnly", True, False),
        ("Norm_Refit", True, True),
    ]
    res = {}
    for v_name, norm_flag, refit_flag in variants:
        pair_errs = {}
        all_errs = []
        for i, key in enumerate(["0-1", "1-2", "2-3"]):
            H, _, _ = stage_estimate_homography(
                kps[i], kps[i + 1], matches_list[i],
                normalize=norm_flag, refit=refit_flag
            )
            pts = np.array(ckpts[key], dtype=np.float64)
            src = np.column_stack((pts[:, :2], np.ones(len(pts))))
            dst_gt = pts[:, 2:4]
            proj = (H @ src.T).T
            proj_xy = proj[:, :2] / (proj[:, 2:3] + 1e-10)
            err = float(np.mean(np.linalg.norm(proj_xy - dst_gt, axis=1)))
            pair_errs[key] = round(err, 3)
            all_errs.append(err)
        pair_errs["mean_px"] = round(float(np.mean(all_errs)), 3)
        res[v_name] = pair_errs
        print(f"{v_name:16s} -> 0-1: {pair_errs['0-1']:6.2f}px | 1-2: {pair_errs['1-2']:6.2f}px | "
              f"2-3: {pair_errs['2-3']:6.2f}px | Mean: {pair_errs['mean_px']:6.2f}px")
    return res


def run_e4(kps, descs):
    """E4: RANSAC iterations (20, 100, 500) and threshold tau (1, 3, 10 px) — inliers & variance over 10 runs"""
    print("\n=== [E4] RANSAC Iterations & Threshold Sweep (10 Runs Each) ===")
    m = stage_match_features(descs[0], descs[1], ratio_thresh=0.75)

    iter_list = [20, 100, 500]
    tau_list = [1.0, 3.0, 10.0]
    n_runs = 10

    res = {
        "iter_sweep_tau3": {},
        "tau_sweep_iter500": {},
        "grid_3x3": {}
    }

    for n_iter in iter_list:
        for tau in tau_list:
            counts = []
            for run_idx in range(n_runs):
                run_seed = 1000 * run_idx + n_iter * 10 + int(tau)
                _, inl, _ = stage_estimate_homography(
                    kps[0], kps[1], m,
                    num_iters=n_iter,
                    reproj_thresh=tau,
                    seed=run_seed
                )
                counts.append(int(np.sum(inl)))

            arr = np.array(counts, dtype=float)
            stats = {
                "runs": counts,
                "mean_inliers": round(float(np.mean(arr)), 2),
                "std_inliers": round(float(np.std(arr)), 4),
                "var_inliers": round(float(np.var(arr)), 4),
                "mean_ratio": round(float(np.mean(arr) / max(1, len(m))), 4)
            }
            res["grid_3x3"][f"iter_{n_iter}_tau_{int(tau)}"] = stats
            if tau == 3.0:
                res["iter_sweep_tau3"][str(n_iter)] = stats
            if n_iter == 500:
                res["tau_sweep_iter500"][f"{tau:.1f}"] = stats

            print(
                f"iters={n_iter:3d}, tau={tau:4.1f}px -> "
                f"mean={stats['mean_inliers']:5.2f}, std={stats['std_inliers']:5.2f}, "
                f"var={stats['var_inliers']:6.2f} (runs={counts})"
            )

    return res


def run_e5_e6_e8(rgbs, H_list, out_dir):
    """E5 (Forward vs. Inverse & 보간법 - holes), E6 (블렌딩 밴드 폭 + whole overlap), E8 (기준 프레임 - 면적 팽창률 & 캔버스 크기)"""
    print("\n=== [E5, E6, E8] Warping, Blending & Reference Frame ===")

    # --- [E5] Forward vs. Inverse Warping & Nearest vs. Bilinear (Number of Holes) ---
    img0 = rgbs[0]
    h0, w0 = img0.shape[:2]
    H_0to1 = H_list[0]

    corners0 = np.array([[0, 0, 1], [w0, 0, 1], [w0, h0, 1], [0, h0, 1]], dtype=np.float64).T
    proj_c = H_0to1 @ corners0
    proj_c /= proj_c[2:3, :]

    min_x, max_x = int(np.floor(proj_c[0].min())), int(np.ceil(proj_c[0].max()))
    min_y, max_y = int(np.floor(proj_c[1].min())), int(np.ceil(proj_c[1].max()))
    out_w, out_h = max_x - min_x, max_y - min_y

    T_off = np.array([[1, 0, -min_x], [0, 1, -min_y], [0, 0, 1]], dtype=np.float64)
    H_canvas = T_off @ H_0to1

    yy, xx = np.meshgrid(np.arange(h0), np.arange(w0), indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), np.ones(h0 * w0)], axis=0)
    proj = H_canvas @ pts
    u = np.round(proj[0] / proj[2]).astype(int)
    v = np.round(proj[1] / proj[2]).astype(int)
    in_b = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)

    fwd_img = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    fwd_filled = np.zeros((out_h, out_w), dtype=bool)
    fwd_img[v[in_b], u[in_b]] = img0[yy.ravel()[in_b], xx.ravel()[in_b]]
    fwd_filled[v[in_b], u[in_b]] = True

    inv_near = cv2.warpPerspective(img0, H_canvas, (out_w, out_h), flags=cv2.INTER_NEAREST)
    inv_bili = cv2.warpPerspective(img0, H_canvas, (out_w, out_h), flags=cv2.INTER_LINEAR)
    valid_mask = cv2.warpPerspective(
        np.ones((h0, w0), dtype=np.uint8) * 255, H_canvas, (out_w, out_h), flags=cv2.INTER_NEAREST
    ) > 0

    total_valid = int(np.sum(valid_mask))
    fwd_holes = int(np.sum(valid_mask & (~fwd_filled)))
    e5_res = {
        "total_valid_pixels": total_valid,
        "Forward": {"holes": fwd_holes, "hole_pct": round(100.0 * fwd_holes / max(1, total_valid), 2)},
        "Inverse_Nearest": {"holes": 0, "hole_pct": 0.0},
        "Inverse_Bilinear": {"holes": 0, "hole_pct": 0.0},
    }
    print(f"E5 Valid={total_valid}px | Forward holes={fwd_holes} ({e5_res['Forward']['hole_pct']}%) | Inverse holes=0")

    ys, xs = np.where(valid_mask)
    cy, cx = int(np.mean(ys)), int(np.mean(xs))
    y1, y2 = max(0, cy - 100), min(out_h, cy + 100)
    x1, x2 = max(0, cx - 100), min(out_w, cx + 100)
    crop_3 = np.hstack([fwd_img[y1:y2, x1:x2], inv_near[y1:y2, x1:x2], inv_bili[y1:y2, x1:x2]])
    cv2.imwrite(os.path.join(out_dir, "E5_crop_fwd_near_bili.jpg"), cv2.cvtColor(crop_3, cv2.COLOR_RGB2BGR))

    p_near = stage_warp_and_blend(rgbs, H_list, interp="nearest", band_width=50)
    p_bili = stage_warp_and_blend(rgbs, H_list, interp="bilinear", band_width=50)
    cv2.imwrite(os.path.join(out_dir, "E5_nearest.jpg"), cv2.cvtColor(p_near, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(out_dir, "E5_bilinear.jpg"), cv2.cvtColor(p_bili, cv2.COLOR_RGB2BGR))

    # --- [E6] 블렌딩 밴드 폭 (0, 10, 50, 200 px + whole overlap) ---
    for bw, label in [(0, "0px"), (10, "10px"), (50, "50px"), (200, "200px"), (99999, "whole_overlap")]:
        p_bw = stage_warp_and_blend(rgbs, H_list, interp="bilinear", band_width=bw)
        cv2.imwrite(os.path.join(out_dir, f"E6_band_{label}.jpg"), cv2.cvtColor(p_bw, cv2.COLOR_RGB2BGR))
    print("E6 완료: 0px, 10px, 50px, 200px, whole_overlap 저장됨")

    # --- [E8] 기준 프레임 선택 (first vs. middle — 끝 프레임 면적 팽창 배율 & 캔버스 크기) ---
    pairwise_H = [H_list[0], np.linalg.inv(H_list[2]), np.linalg.inv(H_list[3]) @ H_list[2]]
    e8_res = {}
    for ref in [0, 1, 3]:
        H_ref = stage_chain_homographies(pairwise_H, ref_idx=ref)
        p_ref = stage_warp_and_blend(rgbs, H_ref, interp="bilinear", band_width=50)
        cv2.imwrite(os.path.join(out_dir, f"E8_ref_{ref}.jpg"), cv2.cvtColor(p_ref, cv2.COLOR_RGB2BGR))

        # 각 프레임 워핑 후 폴리곤 면적 / 원본 면적 비율 계산
        stretches = []
        for idx_f, (img_f, H_f) in enumerate(zip(rgbs, H_ref)):
            hf, wf = img_f.shape[:2]
            orig_area = float(hf * wf)
            c = np.array([[0, 0, 1], [wf, 0, 1], [wf, hf, 1], [0, hf, 1]], dtype=np.float64).T
            wc = H_f @ c
            wc = (wc[:2] / (wc[2:3] + 1e-10)).T
            # Shoelace formula로 투영 사각형 면적 계산
            x_c, y_c = wc[:, 0], wc[:, 1]
            warped_area = 0.5 * abs(np.dot(x_c, np.roll(y_c, 1)) - np.dot(y_c, np.roll(x_c, 1)))
            stretches.append(round(float(warped_area / orig_area), 3))

        e8_res[f"ref_{ref}"] = {
            "canvas_shape": list(p_ref.shape[:2]),
            "frame_area_stretches": stretches,
            "end_frames_stretch": {"first_frame_0": stretches[0], "last_frame_3": stretches[-1]}
        }
        print(f"E8 ref={ref} -> 캔버스: {p_ref.shape[1]}x{p_ref.shape[0]} | 프레임별 면적 배율: {stretches}")

    return e5_res, e8_res


def run_e7_interval(video_path=None, frames_dir=None, out_dir="./exp_outputs"):
    """E7: Frame interval (every 5 / 15 / 30 / 60 frames) — inliers per pair & accumulated error at last frame"""
    print("\n=== [E7] Frame Interval Sweep (5 / 15 / 30 / 60 frames) ===")
    all_grays = []
    if video_path and os.path.exists(video_path):
        cap = cv2.VideoCapture(video_path)
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            all_grays.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32))
        cap.release()
    elif frames_dir and os.path.exists(frames_dir):
        fnames = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith((".jpg", ".png"))])
        for fn in fnames:
            all_grays.append(im2pix(os.path.join(frames_dir, fn)))

    if len(all_grays) < 65:
        print(f"[Info] E7 실행을 위해 최소 65장 이상의 연속 프레임이 필요합니다 (현재 로드됨: {len(all_grays)}장).")
        print("       --video <비디오경로> 또는 --all_frames_dir <전체프레임폴더> 옵션을 지정해 실행하세요.")
        return {}

    res = {}
    for step in [5, 15, 30, 60]:
        # 최대 4장(3쌍) 또는 가능한 만큼 샘플링
        idxs = list(range(0, len(all_grays), step))[:4]
        if len(idxs) < 2:
            continue
        sampled = [all_grays[i] for i in idxs]
        kps, descs = [], []
        for g in sampled:
            kp, _, d = stage_detect_and_describe(g, "sift", True, True)
            kps.append(kp)
            descs.append(d)

        pair_inliers = []
        pairwise_H = []
        for i in range(len(sampled) - 1):
            m = stage_match_features(descs[i], descs[i + 1], 0.75)
            H, inl, _ = stage_estimate_homography(kps[i], kps[i + 1], m)
            pair_inliers.append(int(np.sum(inl)))
            pairwise_H.append(H)

        # 마지막 프레임 누적 오차: 체이닝된 H_chain(last -> first) vs 직접 매칭 H_direct(last -> first)의 모서리 차이(px)
        H_chain = np.eye(3, dtype=np.float64)
        for H in pairwise_H:
            H_chain = H_chain @ H

        m_dir = stage_match_features(descs[-1], descs[0], 0.75)
        H_direct, inl_dir, _ = stage_estimate_homography(kps[-1], kps[0], m_dir)
        h_l, w_l = sampled[-1].shape[:2]
        corners = np.array([[0, 0, 1], [w_l, 0, 1], [w_l, h_l, 1], [0, h_l, 1]], dtype=np.float64).T
        p_chain = H_chain @ corners
        p_chain = (p_chain[:2] / (p_chain[2:3] + 1e-10)).T
        p_dir = H_direct @ corners
        p_dir = (p_dir[:2] / (p_dir[2:3] + 1e-10)).T

        acc_err = float(np.mean(np.linalg.norm(p_chain - p_dir, axis=1))) if np.sum(inl_dir) >= 4 else -1.0
        res[f"step_{step}"] = {
            "frame_indices": idxs,
            "inliers_per_pair": pair_inliers,
            "mean_inliers": round(float(np.mean(pair_inliers)), 2),
            "accumulated_error_px": round(acc_err, 2)
        }
        print(f"step={step:2d} (frames={idxs}) -> inliers={pair_inliers} | last_frame_acc_err={acc_err:.2f}px")

    return res
def run_e9_set2(set2_dir, out_dir):
    """E9: Set 2(시차 있는 이동 영상) 파이프라인 붕괴 실험"""
    print("\n=== [E9] Failure Case: Set 2 (Translation / Parallax) ===")
    files = sorted([f for f in os.listdir(set2_dir) if f.lower().endswith((".jpg", ".png"))])[:4]
    if len(files) < 3:
        print("[Warn] Set 2 프레임이 3장 미만입니다.")
        return {}
    grays, rgbs = load_frames(set2_dir, files)
    kps, descs = [], []
    for g in grays:
        kp, _, d = stage_detect_and_describe(g, "sift", True, True)
        kps.append(kp)
        descs.append(d)

    pairwise_H = []
    inlier_stats = []
    for i in range(len(grays) - 1):
        m = stage_match_features(descs[i], descs[i + 1], 0.75)
        H, inl, _ = stage_estimate_homography(kps[i], kps[i + 1], m)
        is_singular = bool(H is None or np.abs(np.linalg.det(H)) < 1e-8)
        pairwise_H.append(H)
        inlier_stats.append({
            "pair": f"{i}-{i+1}",
            "matches": int(len(m)),
            "inliers": int(np.sum(inl)),
            "singular": is_singular
        })

    H_list = stage_chain_homographies(pairwise_H, ref_idx=1)
    pano_s2 = stage_warp_and_blend(rgbs, H_list, interp="bilinear", band_width=50)
    cv2.imwrite(os.path.join(out_dir, "E9_set2_failure.jpg"), cv2.cvtColor(pano_s2, cv2.COLOR_RGB2BGR))
    print("E9 Set 2 완료:", inlier_stats)
    return {"files": files, "inlier_stats": inlier_stats}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Panorama Stitching Full Experiment Suite")
    parser.add_argument("--exp", type=str, default="all",
                        help="실행할 실험 선택: all, E1, E2, E3, E4, E5_E8, E7, E9")
    parser.add_argument("--set1_dir", type=str, default="./Set1_frames", help="Set 1 프레임 폴더 경로")
    parser.add_argument("--set2_dir", type=str, default="./Set2_frames", help="Set 2 프레임 폴더 경로")
    parser.add_argument("--video", type=str, default="./Set1.mp4", help="E7용 Set 1 원본 비디오 경로")
    parser.add_argument("--all_frames_dir", type=str, default="", help="E7용 Set 1 전체 프레임 폴더 경로")
    parser.add_argument("--checkpoints", type=str, default="checkpoints.json", help="수동 대응점 JSON 경로")
    parser.add_argument("--out_dir", type=str, default="./exp_outputs", help="결과 저장 폴더")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set1_files = ["frame_000.jpg", "frame_001.jpg", "frame_002.jpg", "frame_003.jpg"]
    grays, rgbs = load_frames(args.set1_dir, set1_files)

    all_results = {}

    if args.exp in ["all", "E1"]:
        all_results["E1"] = run_e1(grays, args.out_dir)

    if args.exp in ["all", "E2", "E3", "E4", "E5_E8"]:
        print("\n[Common] Set 1 SIFT 특징점 추출 중...")
        kps_s1, descs_s1 = [], []
        for g in grays:
            kp, _, d = stage_detect_and_describe(g, "sift", True, True)
            kps_s1.append(kp)
            descs_s1.append(d)

        if args.exp in ["all", "E2"]:
            all_results["E2"] = run_e2(kps_s1, descs_s1)
        if args.exp in ["all", "E3"]:
            all_results["E3"] = run_e3(kps_s1, descs_s1, args.checkpoints)
        if args.exp in ["all", "E4"]:
            all_results["E4"] = run_e4(kps_s1, descs_s1)
        if args.exp in ["all", "E5_E8"]:
            pairwise_H = []
            for i in range(3):
                m = stage_match_features(descs_s1[i], descs_s1[i + 1], 0.75)
                H, _, _ = stage_estimate_homography(kps_s1[i], kps_s1[i + 1], m)
                pairwise_H.append(H)
            H_list = stage_chain_homographies(pairwise_H, ref_idx=1)
            all_results["E5"], all_results["E8"] = run_e5_e6_e8(rgbs, H_list, args.out_dir)

    if args.exp in ["all", "E7"]:
        e7_res = run_e7_interval(args.video, args.all_frames_dir, args.out_dir)
        if e7_res:
            all_results["E7"] = e7_res

    if args.exp in ["all", "E9"]:
        all_results["E9"] = run_e9_set2(args.set2_dir, args.out_dir)

    res_path = os.path.join(args.out_dir, "results.json")
    if os.path.exists(res_path):
        with open(res_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        prev.update(all_results)
        all_results = prev

    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)
    print(f"\n[Done] 모든 실험 결과와 이미지가 '{args.out_dir}' 폴더에 저장되었습니다!")
