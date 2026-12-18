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
Segmentation server: objects in an image from a text description, with SAM 3.

POST /segment?text=red+cube, body: a PNG or JPEG image
  -> {"objects": [{"score": 0.93, "rle": [1200, 14, ...]}]}
     rle: run lengths of the mask in row order, starting with the background.
GET /health -> {"ready": true}

Any server with this interface can take its place.
"""

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

MAX_BODY = 32 * 1024 * 1024


def run_lengths(mask):
    """Encode a bool mask."""
    flat = np.concatenate([[False], mask.ravel()])
    changes = np.flatnonzero(flat[1:] != flat[:-1])
    return np.diff(np.concatenate([[0], changes, [mask.size]])).tolist()


def load_sam3():
    """Return the function (image, text) -> [(score, mask)]. Downloads the weights once."""
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    processor = Sam3Processor(build_sam3_image_model(), confidence_threshold=0.3)

    def segment(image, text):
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = processor.set_text_prompt(prompt=text, state=processor.set_image(image))
        masks = out['masks'].squeeze(1).cpu().numpy()
        return list(zip(out['scores'].float().cpu().tolist(), masks))
    return segment


def make_handler(segment):
    """HTTP handler around segment()."""
    class Handler(BaseHTTPRequestHandler):

        def _answer(self, code, data):
            body = json.dumps(data).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            ok = self.path == '/health'
            self._answer(200 if ok else 404, {'ready': True} if ok else {'error': 'not found'})

        def do_POST(self):
            url = urlparse(self.path)
            text = parse_qs(url.query).get('text', [''])[0].strip()
            length = int(self.headers.get('Content-Length') or 0)
            if url.path != '/segment' or not text or not 0 < length <= MAX_BODY:
                return self._answer(400, {'error': 'POST /segment?text=... with an image'})
            try:
                image = Image.open(io.BytesIO(self.rfile.read(length))).convert('RGB')
            except OSError as e:
                return self._answer(400, {'error': f'not an image: {e}'})
            try:
                found = segment(image, text)
            except RuntimeError as e:  # CUDA out of memory, above all
                return self._answer(500, {'error': str(e)})
            self._answer(200, {'objects': [
                {'score': score, 'rle': run_lengths(mask)} for score, mask in found]})
    return Handler


if __name__ == '__main__':
    handler = make_handler(load_sam3())
    address = os.environ.get('HOST', '127.0.0.1'), int(os.environ.get('PORT', '8765'))
    print(f'Ready on http://{address[0]}:{address[1]}', flush=True)
    HTTPServer(address, handler).serve_forever()
