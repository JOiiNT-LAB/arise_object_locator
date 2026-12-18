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

"""Image conversions, and the client against the real server code with a fake model."""

from http.server import HTTPServer
import importlib.util
import pathlib
import threading

import numpy as np
from arise_object_locator.segmenter import image_to_bgr, image_to_depth, segment
import pytest
from sensor_msgs.msg import Image

SERVER = pathlib.Path(__file__).resolve().parents[2] / 'sam3_server' / 'server.py'


def message(array, encoding, padding=0):
    raw = np.ascontiguousarray(array).view(np.uint8).reshape(array.shape[0], -1)
    raw = np.pad(raw, ((0, 0), (0, padding)))
    return Image(height=array.shape[0], width=array.shape[1], encoding=encoding,
                 step=raw.shape[1], data=raw.tobytes())


def test_images():
    rgb = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
    assert (image_to_bgr(message(rgb, 'rgb8', padding=4)) == rgb[:, :, ::-1]).all()
    assert (image_to_bgr(message(rgb, 'bgr8')) == rgb).all()
    mm = np.array([[0, 450], [1000, 65535]], np.uint16)
    assert image_to_depth(message(mm, '16UC1', padding=2)) == pytest.approx(mm / 1000)
    m = np.array([[0.45, np.inf]], np.float32)
    assert (image_to_depth(message(m, '32FC1')) == m).all()
    with pytest.raises(ValueError):
        image_to_depth(message(mm, 'mono16'))


@pytest.fixture
def server():
    spec = importlib.util.spec_from_file_location('sam3_http', SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def fake_model(image, text):
        red = np.array(image)[:, :, 0] > 128
        if text == 'crash':
            raise RuntimeError('CUDA out of memory')
        return [(0.4, ~red), (0.9, red)] if text == 'red cube' else []
    http = HTTPServer(('127.0.0.1', 0), module.make_handler(fake_model))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{http.server_port}'
    http.shutdown()


def test_segment(server):
    bgr = np.zeros((20, 30, 3), np.uint8)
    bgr[0:5, 0:7, 2] = 255
    (score, mask), (_, rest) = segment(server, bgr, 'red cube', 5)
    assert score == 0.9
    assert (mask == (bgr[:, :, 2] > 0)).all()
    assert (rest == ~mask).all()
    assert segment(server, bgr, 'green ball', 5) == []
    with pytest.raises(RuntimeError, match='does not answer'):
        segment(server, bgr, 'crash', 5)


def test_server_off():
    with pytest.raises(RuntimeError, match='does not answer'):
        segment('http://127.0.0.1:9', np.zeros((4, 4, 3), np.uint8), 'red cube', 1)


def test_bgr_to_image_round_trip():
    from arise_object_locator.segmenter import bgr_to_image
    from std_msgs.msg import Header
    bgr = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    msg = bgr_to_image(bgr, Header(frame_id='camera'))
    assert (msg.encoding, msg.header.frame_id) == ('bgr8', 'camera')
    assert np.array_equal(image_to_bgr(msg), bgr)
