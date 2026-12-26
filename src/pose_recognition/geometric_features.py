import numpy as np

EPS = 1e-6

# COCO keypoint indices
NOSE, L_EYE, R_EYE = 0, 1, 2
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

POINT_NAMES = [
    "face_center",
    "l_elbow", "r_elbow",
    "l_wrist", "r_wrist",
]
EXTRA_NAMES = [
    "wrist_dist",
    "l_wrist_face_dist", "r_wrist_face_dist",
    "l_armpit_angle", "r_armpit_angle",
    "l_elbow_angle", "r_elbow_angle",
]
FEATURE_NAMES = [
    *(f"{name}_{axis}" for name in POINT_NAMES for axis in ("x", "y")),
    *EXTRA_NAMES,
]


def calculate_angle(a, b, c):       # Point b is the apex
    b = np.asarray(b, dtype=float)
    ba = np.asarray(a, dtype=float) - b     # Calculationg vector BA
    bc = np.asarray(c, dtype=float) - b     # Calculationg vector BC

    norm_ba = np.linalg.norm(ba)        # Calculating |BA| and |BC|
    norm_bc = np.linalg.norm(bc)
    if norm_ba < EPS or norm_bc < EPS:      # Discarding points close to eachother
        return np.nan

    cos_angle = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)       # (BA x BC) / (|BA| * |BC|)
    return float(np.arccos(cos_angle))      # Conversion to radians


def extract_features(kpts_xy, kpts_conf=None, min_conf=0.3):
    # Convert (0.0, 0.0) points (YOLO invalid/occluded/hidden points) to Nan (useful info for the RF algorithm)
    pts = np.asarray(kpts_xy, dtype=float).copy()
    pts[np.all(pts == 0, axis=1)] = np.nan
    if kpts_conf is not None:
        pts[np.asarray(kpts_conf) < min_conf] = np.nan

    # Calculate face_center only from valid points
    face_pts = pts[[NOSE, L_EYE, R_EYE]]
    valid_face = face_pts[~np.isnan(face_pts).any(axis=1)]
    face_center = valid_face.mean(axis=0) if len(valid_face) else np.array([np.nan, np.nan])

    shoulder_mid = (pts[L_SHOULDER] + pts[R_SHOULDER]) / 2.0
    hip_mid = (pts[L_HIP] + pts[R_HIP]) / 2.0

    # Check if the person is standing straight (not bent over)
    torso_len = float(np.linalg.norm(shoulder_mid - hip_mid))
    if np.isnan(torso_len) or torso_len < 1.0:
        return None

    # Normalize points and lengths
    points = np.array([
        face_center,
        pts[L_ELBOW], pts[R_ELBOW],
        pts[L_WRIST], pts[R_WRIST],
    ])
    normalized = ((points - shoulder_mid) / torso_len).ravel().tolist()

    # Calculate additional features
    extras = [
        np.linalg.norm(pts[L_WRIST] - pts[R_WRIST]) / torso_len,        # wrist distance
        np.linalg.norm(pts[L_WRIST] - face_center) / torso_len,         # left wrist to face distance
        np.linalg.norm(pts[R_WRIST] - face_center) / torso_len,         # right wrist to face distance
        calculate_angle(pts[L_HIP], pts[L_SHOULDER], pts[L_ELBOW]),     # left armpit angle
        calculate_angle(pts[R_HIP], pts[R_SHOULDER], pts[R_ELBOW]),     # right armpit angle
        calculate_angle(pts[L_SHOULDER], pts[L_ELBOW], pts[L_WRIST]),   # left elbow angle
        calculate_angle(pts[R_SHOULDER], pts[R_ELBOW], pts[R_WRIST]),   # right elbow angle
    ]

    return np.asarray(normalized + extras, dtype=float)