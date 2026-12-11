"""Pose conventions (OpenCV camera, world z up) and the homographies for the heading and camera-height warps.
Yaw warps are exact for every point; height warps are exact only on the road plane."""
import numpy as np
import cv2


def cond_name(yaw, dz):
    return f"y{int(round(yaw)):+d}_z{dz:+.1f}"


def rotz(deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def deviate(c2w, yaw=0.0, dz=0.0):
    out = np.array(c2w, np.float64).copy()
    out[:3, :3] = rotz(yaw) @ out[:3, :3]
    out[2, 3] += dz
    return out


def homography(K, c2w0, c2w1, h=None):
    """Pixel map from the image at pose 0 to the image at pose 1 (see module doc). h = camera height above the road
    plane at pose 0 (needed only if the centers differ)."""
    K = np.asarray(K, np.float64); c0, c1 = np.asarray(c2w0, np.float64), np.asarray(c2w1, np.float64)
    R0, R1, C0, C1 = c0[:3, :3], c1[:3, :3], c0[:3, 3], c1[:3, 3]
    M = R1.T @ R0
    if np.linalg.norm(C1 - C0) > 1e-6:
        assert h is not None and h > 0.3, "plane homography needs the camera height"
        n0 = R0.T @ np.array([0.0, 0.0, 1.0])
        M = M - np.outer(R1.T @ (C0 - C1), n0) / h
    Hm = K @ M @ np.linalg.inv(K)
    return Hm / Hm[2, 2]


def warp_img(img, Hm, interp=cv2.INTER_LANCZOS4):
    """Warp an image of pose 0 into pose 1 with Lanczos-4, since bilinear blurs the pseudo-ground truth.
    Returns (warped, valid), where valid marks pixels whose source lies inside the frame."""
    h, w = img.shape[:2]
    out = cv2.warpPerspective(img, Hm, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpPerspective(np.ones((h, w), np.uint8), Hm, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0  # drop interpolated border pixels
    return out, valid


def warp_pts(pts, Hm):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ Hm.T
    ok = q[:, 2] > 1e-6
    return q[:, :2] / np.where(ok, q[:, 2], 1)[:, None], ok


def warp_lanes(lanes, Hm, W, H):
    out = []
    for l in lanes:
        q, ok = warp_pts(l, Hm)
        ok &= (q[:, 0] > -W) & (q[:, 0] < 2 * W) & (q[:, 1] > -H) & (q[:, 1] < 2 * H)
        if ok.sum() >= 2:
            out.append(q[ok].tolist())
    return out


def warp_boxes(b, Hm, W, H):
    """Axis-aligned box around the warped corners (exact corners for a pure rotation, box re-fitted)."""
    if len(b) == 0:
        return b.reshape(0, 4)
    out = []
    for x1, y1, x2, y2 in b:
        q, _ = warp_pts([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], Hm)
        out.append([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])
    out = np.array(out)
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, W); out[:, [1, 3]] = out[:, [1, 3]].clip(0, H)
    return out


def camera_heights(c2w, lidar, radius=4.0, pct=10):
    """Per-frame camera height above the LiDAR ground (m); falls back to the clip median where the cloud is sparse."""
    from scipy.spatial import cKDTree
    C = np.asarray(c2w)[:, :3, 3]; tr = cKDTree(lidar[:, :2]); hs = np.full(len(C), np.nan)
    for i, c in enumerate(C):
        idx = tr.query_ball_point(c[:2], radius)
        if len(idx) > 20:
            hs[i] = c[2] - np.percentile(lidar[idx, 2], pct)
    med = np.nanmedian(hs)
    hs[~np.isfinite(hs) | (np.abs(hs - med) > 0.5)] = med
    return hs
