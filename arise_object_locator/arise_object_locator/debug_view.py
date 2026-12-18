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

"""What the model saw: the camera image with the masks, their scores and the answer on top."""

import cv2
import numpy as np

_KEPT, _DROPPED = (0, 200, 0), (150, 150, 150)  # BGR: above min_score, below it
_FAILED = (0, 0, 230)


def overlay(bgr, found, min_score, name, message, success):
    """
    Return a copy of bgr with every mask in found drawn on it.

    found: [(score, mask)] as segment() returns it. Masks below min_score are grey.
    The first line of text is the answer: green if success, red otherwise.
    """
    image = bgr.copy()
    for score, mask in found:
        color = _KEPT if score >= min_score else _DROPPED
        image[mask] = (0.5 * image[mask] + 0.5 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 2)
        ys, xs = np.nonzero(mask)
        if len(xs):
            _text(image, f'{name} {score:.2f}', (int(xs.min()), max(int(ys.min()) - 6, 14)),
                  color)
    _text(image, message, (6, 18), _KEPT if success else _FAILED)
    return image


def _text(image, text, origin, color):
    for thickness, ink in ((3, (0, 0, 0)), (1, color)):  # dark outline, readable on any scene
        cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, thickness,
                    cv2.LINE_AA)
