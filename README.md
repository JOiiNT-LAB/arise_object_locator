# arise_object_locator

Finds an object from a short description ("red cube") and measures its pose with an RGB-D camera. No marker, no training.

| Folder | Content |
|---|---|
| `arise_object_locator` | the ROS 2 node: mask + depth → pose |
| `arise_object_locator_msgs` | the service `LocateObject` and the skill `locate_object` (ROS4HRI format) |
| `sam3_server` | the segmentation model, SAM 3, in its own container |

```
/locate_object "red cube"
      │
arise_object_locator ── image + text ──► sam3_server      (HTTP, same machine)
      │        ◄──── masks ───────
      └─ mask + aligned depth + camera TF ──► pose
```

## What it can and cannot locate

- **Made for** simple objects standing on a horizontal surface and seen from above: boxes, cubes, cans.
- **The pose** is the centre of the top face, z up, x along the long side. A square object gets the angle closest to 0
  within ±45°, a rectangular one within ±90°, a round one 0: it cannot tell the front from the back.
- **It refuses**, with the reason, when the object is not in the image, several match, it is cut by the edge of the
  image, or the depth is missing (shiny, transparent or too close).
- Descriptions work best in English. The chat translates them ("cubo rosso" becomes "red cube").
- **Describe what it looks like**: colour, shape, a label ("black box with a white label"). The model knows common
  objects, not your names for them: "IDPN" or "the piece" find nothing, or the wrong thing.

## SAM 3 weights

Meta gives them on request, under the [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE): read it
before use. They are not part of this repository nor of the image.

1. Ask for access on [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3).
2. Create a read token and write it in a file `.env` next to the `docker-compose.yml` you start: `HF_TOKEN=hf_...`
   (the file is ignored by git).
3. Start the server. The first start downloads the weights into the volume `sam3_models`; then the token can go.

```bash
docker compose up -d --build
docker logs -f arise_sam3_server        # until "Ready on http://127.0.0.1:8765"
```

It needs an NVIDIA GPU.

## Use

```bash
colcon build --packages-up-to arise_object_locator
ros2 launch arise_object_locator arise_object_locator.launch.py base_frame:=fr3_link0    # use_sim_time:=true in simulation
ros2 service call /locate_object arise_object_locator_msgs/srv/LocateObject "{object_name: red cube}"
```

| Parameter | Default | |
|---|---|---|
| `base_frame` | `fr3_link0` | frame with z up |
| `color_topic`, `depth_topic`, `camera_info_topic` | RealSense names | depth aligned to color, 16UC1 or 32FC1 |
| `min_score` | `0.5` | detections below this are ignored |
| `server_url`, `server_timeout_s` | `http://127.0.0.1:8765`, `10.0` | |

With a RealSense, start the driver with `align_depth.enable:=true`.

To see what the model saw, watch `/object_locator/debug_image` (e.g. `ros2 run rqt_image_view rqt_image_view`):
after each request, the camera image with the masks (green: kept, grey: below `min_score`), their
scores and the answer, also when the object is refused.

## Another model

Any server that answers `POST /segment?text=...` as described in [`server.py`](sam3_server/server.py) can replace SAM 3.

## Licence

Apache-2.0. SAM 3 is Meta's, under the SAM License.
