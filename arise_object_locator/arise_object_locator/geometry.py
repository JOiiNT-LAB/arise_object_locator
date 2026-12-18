# Copyright 2026 Intellimech
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
From an object's mask and the aligned depth image to its pose. No ROS, no model.

Meant for simple objects standing on a horizontal surface and seen from above: the pose is the
centre of the top face, z up, turned like the smallest rectangle around that face.
"""

import math

import cv2
import numpy as np

MIN_POINTS = 150          # on the top face
MIN_DEPTH_COVERAGE = 0.5  # share of the mask with a depth reading
TOP_FACE_BAND_M = 0.008   # points this close to the top height belong to the top face
SQUARE_MAX_ASPECT = 1.15  # sides this similar: the same every 90 deg
ROUND_MAX_FILL = 0.88     # a disc fills 0.785 of its rectangle, a square 1.0
SURROUND_PX = 25          # width of the ring around the mask where the support is measured


def object_pose(mask, depth, k, rot_up_cam):
    """
    Return rotation (3, 3), position (3,) and size (3,) of the object in the camera frame.

    size: long side and short side of the top face, height above what is around the object.

    mask: (h, w) bool. depth: (h, w) in metres, 0 / NaN / inf where unknown. k: (3, 3) camera
    matrix. rot_up_cam: (3, 3) rotation from the camera to a frame with z up (the robot base).
    Raises ValueError, with a reason for the operator, when the pose would not be reliable.
    """
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise ValueError('it is cut by the edge of the image')
    # Depth mixes object and background along the contour: leave those pixels out.
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    valid = inner & np.isfinite(depth) & (depth > 0)
    if valid.sum() < max(MIN_POINTS, MIN_DEPTH_COVERAGE * inner.sum()):
        raise ValueError('too few depth readings on it (too small, too close or reflective)')

    v, u = np.nonzero(valid)
    z = depth[v, u].astype(np.float64)
    cam = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=1)
    up = cam @ rot_up_cam.T

    # Highest level of the object, ignoring a few stray readings above it.
    top_z = np.percentile(up[:, 2], 98)
    top = up[np.abs(up[:, 2] - top_z) < TOP_FACE_BAND_M]
    if len(top) < MIN_POINTS:
        raise ValueError('its top face is not visible enough')
    height = np.median(top[:, 2])

    # In mm around the mean: cv2 works in float32.
    mean = top[:, :2].mean(axis=0)
    hull = cv2.convexHull(((top[:, :2] - mean) * 1000).astype(np.float32))
    centre, size, _ = rect = cv2.minAreaRect(hull)
    if min(size) < 1.0:
        raise ValueError('its top face is not visible enough')
    corners = cv2.boxPoints(rect)
    sides = corners[1] - corners[0], corners[2] - corners[1]
    long_side = max(sides, key=np.linalg.norm)
    yaw = math.atan2(long_side[1], long_side[0])
    square = max(size) / min(size) < SQUARE_MAX_ASPECT
    if square and cv2.contourArea(hull) / (size[0] * size[1]) < ROUND_MAX_FILL:
        yaw = 0.0  # round: any direction is as good
    else:
        # Turned by its symmetry it looks the same: take the angle closest to 0.
        sym = math.pi / 2 if square else math.pi
        yaw = (yaw + sym / 2) % sym - sym / 2

    c, s = math.cos(yaw), math.sin(yaw)
    rot_up_obj = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    position = np.array([*(mean + np.array(centre) / 1000), height])
    above = height - _support(mask, depth, k, rot_up_cam)
    size = np.array([max(size) / 1000, min(size) / 1000, above])
    return rot_up_cam.T @ rot_up_obj, rot_up_cam.T @ position, size


def _support(mask, depth, k, rot_up_cam):
    """Height of the surface around the object; high rather than low, if it is uneven."""
    def grown(px):
        return cv2.dilate(mask.astype(np.uint8), np.ones((2 * px + 1,) * 2, np.uint8)) > 0
    v, u = np.nonzero(grown(SURROUND_PX) & ~grown(3) & np.isfinite(depth) & (depth > 0))
    if len(v) < MIN_POINTS:
        raise ValueError('the surface around it is not visible enough')
    z = depth[v, u].astype(np.float64)
    cam = np.stack([(u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z], axis=1)
    # 75: part of the ring may look past the edge of the table, down to the floor.
    return np.percentile(cam @ rot_up_cam[2], 75)


def quaternion_to_matrix(x, y, z, w):
    """Rotation matrix of a unit quaternion."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quaternion(m):
    """Quaternion (x, y, z, w) of a rotation matrix, stable for every rotation."""
    # Largest eigenvector of this matrix (Bar-Itzhack).
    (a, b, c), (d, e, f), (g, h, i) = m
    _, vectors = np.linalg.eigh(np.array([
        [a - e - i, b + d, c + g, h - f],
        [b + d, e - a - i, f + h, c - g],
        [c + g, f + h, i - a - e, d - b],
        [h - f, c - g, d - b, a + e + i]]) / 3)
    return vectors[:, -1]
