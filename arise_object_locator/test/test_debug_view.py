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

import numpy as np
from arise_object_locator.debug_view import overlay


def scene():
    bgr = np.full((120, 160, 3), 255, np.uint8)
    kept = np.zeros((120, 160), bool)
    kept[60:90, 20:50] = True
    dropped = np.zeros((120, 160), bool)
    dropped[60:90, 100:130] = True
    return bgr, [(0.9, kept), (0.3, dropped)]


def test_masks_tinted_by_score_and_input_untouched():
    bgr, found = scene()
    image = overlay(bgr, found, 0.5, 'red cube', 'not located', False)
    assert (bgr == 255).all()
    green, grey = image[75, 35], image[75, 115]
    assert green[1] > green[0] and green[1] > green[2]
    assert grey[0] == grey[1] == grey[2] < 255


def test_no_masks_still_draws_the_answer():
    bgr, _ = scene()
    image = overlay(bgr, [], 0.5, 'red cube', 'server down', False)
    assert image.shape == bgr.shape
    assert (image[:24] != 255).any() and (image[40:] == 255).all()
