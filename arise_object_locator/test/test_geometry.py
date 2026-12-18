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

"""Pose from mask and depth, on scenes rendered by ray casting from a tilted camera."""

import math

from arise_object_locator.geometry import matrix_to_quaternion, object_pose, quaternion_to_matrix
import numpy as np
import pytest

K = np.array([[460.0, 0, 320], [0, 460.0, 240], [0, 0, 1]])
TABLE_Z = 0.2


def camera(tilt_deg=15.0):
    """Rotation camera -> base (z up) of a camera looking down, tilted, and its position."""
    down = np.diag([1.0, -1.0, -1.0])
    a = math.radians(tilt_deg)
    tilt = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    return tilt @ down, np.array([0.5, -0.12, 0.65])


def render(centre, size, yaw, rot, eye):
    """Depth image and mask of a box on the table."""
    v, u = np.mgrid[0:480, 0:640]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    d = rays @ rot.T
    table = (TABLE_Z - eye[2]) / d[..., 2]
    c, s = math.cos(yaw), math.sin(yaw)
    to_box = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    o, d = to_box @ (eye - centre), d @ to_box.T
    with np.errstate(divide='ignore'):
        a, b = (-size / 2 - o) / d, (size / 2 - o) / d
    near, far = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
    mask = (near < far) & (near > 0)
    return np.where(mask, near, table), mask


def locate(depth, mask, rot, eye):
    r, p, _ = object_pose(mask, depth, K, rot)
    r = rot @ r
    return rot @ p + eye, math.degrees(math.atan2(r[1, 0], r[0, 0])), r


@pytest.mark.parametrize('yaw_deg', [-40, -10, 0, 25, 44])
def test_cube(yaw_deg):
    rot, eye = camera()
    centre = np.array([0.52, 0.03, TABLE_Z + 0.03])
    depth, mask = render(centre, np.full(3, 0.06), math.radians(yaw_deg), rot, eye)
    p, yaw, r = locate(depth + np.random.default_rng(0).normal(0, 0.001, depth.shape),
                       mask, rot, eye)
    assert np.linalg.norm(p - (centre + [0, 0, 0.03])) < 0.003
    assert abs((yaw - yaw_deg + 45) % 90 - 45) < 3
    assert r[2, 2] == pytest.approx(1)


@pytest.mark.parametrize('yaw_deg', [-80, 0, 30, 80])
def test_rectangle_gives_its_long_side(yaw_deg):
    rot, eye = camera()
    centre = np.array([0.5, 0.0, TABLE_Z + 0.02])
    depth, mask = render(centre, np.array([0.09, 0.05, 0.04]), math.radians(yaw_deg), rot, eye)
    p, yaw, _ = locate(depth, mask, rot, eye)
    assert np.linalg.norm(p - (centre + [0, 0, 0.02])) < 0.003
    assert abs((yaw - yaw_deg + 90) % 180 - 90) < 2


@pytest.mark.parametrize('size', [(0.06, 0.06, 0.06), (0.09, 0.05, 0.02)])
def test_size(size):
    rot, eye = camera()
    centre = np.array([0.5, 0.0, TABLE_Z + size[2] / 2])
    depth, mask = render(centre, np.array(size), 0.3, rot, eye)
    assert object_pose(mask, depth, K, rot)[2] == pytest.approx(size, abs=0.003)


def test_size_at_the_edge_of_the_table():
    rot, eye = camera(0)
    centre = np.array([0.5, 0.0, TABLE_Z + 0.02])
    depth, mask = render(centre, np.array([0.06, 0.06, 0.04]), 0.0, rot, eye)
    floor = ~mask & (np.mgrid[0:480, 0:640][1] > np.nonzero(mask)[1].max())
    depth[floor] += 0.2
    assert object_pose(mask, depth, K, rot)[2][2] == pytest.approx(0.04, abs=0.003)


def test_round_object_is_not_turned():
    rot, eye = camera(0)
    v, u = np.mgrid[0:480, 0:640]
    mask = (u - 320) ** 2 + (v - 240) ** 2 < 40 ** 2
    _, yaw, _ = locate(np.full(mask.shape, 0.4), mask, rot, eye)
    assert yaw == pytest.approx(0, abs=1e-6)


def test_unreliable_views_are_refused():
    rot, eye = camera(0)
    depth = np.full((480, 640), 0.4)
    mask = np.zeros(depth.shape, bool)
    mask[0:60, 100:160] = True
    with pytest.raises(ValueError, match='edge'):
        object_pose(mask, depth, K, rot)
    mask = np.roll(mask, 100, axis=0)
    for hole in (0.0, np.nan, np.inf):
        with pytest.raises(ValueError, match='depth'):
            object_pose(mask, np.full(depth.shape, hole), K, rot)


def test_quaternion_round_trip():
    for q in ([0, 0, 0, 1], [1, 0, 0, 0], [0.5, -0.5, 0.5, 0.5], [0.924, 0.382, 0.0, 0.018]):
        q = np.array(q) / np.linalg.norm(q)
        assert abs(matrix_to_quaternion(quaternion_to_matrix(*q)) @ q) == pytest.approx(1)
