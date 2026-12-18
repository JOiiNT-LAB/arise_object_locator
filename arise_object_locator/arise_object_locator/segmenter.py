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

"""Client of the segmentation server (sam3_server), and images to and from ROS messages."""

import json
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
from sensor_msgs.msg import Image

_CHANNELS = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}


def image_to_bgr(msg):
    """Convert a color sensor_msgs/Image (not cv_bridge: the apt one fails with NumPy 2)."""
    if msg.encoding not in _CHANNELS:
        raise ValueError(f'color image in {msg.encoding}, expected one of {list(_CHANNELS)}')
    n = _CHANNELS[msg.encoding]
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    image = rows[:, :msg.width * n].reshape(msg.height, msg.width, n)[:, :, :3]
    return np.ascontiguousarray(image[:, :, ::-1] if msg.encoding.startswith('rgb') else image)


def bgr_to_image(bgr, header):
    """Convert a BGR array to a bgr8 sensor_msgs/Image with the given header."""
    msg = Image(header=header, height=bgr.shape[0], width=bgr.shape[1], encoding='bgr8',
                step=bgr.shape[1] * 3)
    msg.data = np.ascontiguousarray(bgr, dtype=np.uint8).tobytes()
    return msg


def image_to_depth(msg):
    """Convert a depth sensor_msgs/Image to metres: 16UC1 (mm, RealSense) or 32FC1 (m, Gazebo)."""
    dtype, scale = {'16UC1': (np.uint16, 0.001), '32FC1': (np.float32, 1.0)}.get(
        msg.encoding, (None, None))
    if dtype is None:
        raise ValueError(f'depth image in {msg.encoding}, expected 16UC1 or 32FC1')
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    size = np.dtype(dtype).itemsize
    values = np.ascontiguousarray(rows[:, :msg.width * size]).view(dtype)
    return values.astype(np.float32) * scale


def segment(url, bgr, text, timeout_s):
    """Return [(score, mask)] for the objects matching text, best first. Raises RuntimeError."""
    png = cv2.imencode('.png', bgr)[1].tobytes()
    request = urllib.request.Request(
        f'{url}/segment?{urllib.parse.urlencode({"text": text})}', data=png,
        headers={'Content-Type': 'image/png'})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            found = json.load(response)['objects']
    except (OSError, ValueError, KeyError) as e:  # URLError and timeouts are OSError
        raise RuntimeError(f'the segmentation server at {url} does not answer ({e})') from e
    return sorted(((o['score'], _decode(o['rle'], bgr.shape[:2])) for o in found),
                  key=lambda o: -o[0])


def _decode(rle, shape):
    """Mask from run lengths in row order, starting with the number of background pixels."""
    values = np.arange(len(rle)) % 2 == 1
    return np.repeat(values, rle).reshape(shape)
