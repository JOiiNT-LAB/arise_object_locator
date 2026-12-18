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
ROS node: /locate_object finds one object from its description and measures its pose.

It works on request, on an image taken after the request, so the model uses the GPU only when
asked and the answer never describes an old scene.
"""

import threading
import time

from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
from arise_object_locator.geometry import matrix_to_quaternion, object_pose, quaternion_to_matrix
from arise_object_locator.debug_view import overlay
from arise_object_locator.segmenter import bgr_to_image, image_to_bgr, image_to_depth, segment
from arise_object_locator_msgs.srv import LocateObject
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener

IMAGE_TIMEOUT_S = 3.0


class ObjectLocator(Node):

    def __init__(self):
        super().__init__('object_locator')
        self.declare_parameter('server_url', 'http://127.0.0.1:8765')
        self.declare_parameter('server_timeout_s', 10.0)
        self.declare_parameter('min_score', 0.5)
        self.declare_parameter('base_frame', 'fr3_link0')  # any frame with z up
        self.declare_parameter('color_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')

        self._new_images = threading.Condition()
        self._images = None
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        topics = [(Image, 'color_topic'), (Image, 'depth_topic'),
                  (CameraInfo, 'camera_info_topic')]
        self._subscribers = [
            Subscriber(self, kind, self._value(name), qos_profile=qos_profile_sensor_data)
            for kind, name in topics]
        self._sync = ApproximateTimeSynchronizer(self._subscribers, queue_size=10, slop=0.02)
        self._sync.registerCallback(self._on_images)
        # Own group: the images keep arriving while a request waits for them.
        self.create_service(LocateObject, '/locate_object', self._on_request,
                            callback_group=MutuallyExclusiveCallbackGroup())
        # What the model saw at the last request, masks and answer on top: for people, not for
        # the robot. Published also when the object is refused, as long as there was an image.
        # Latched: a viewer that connects later still gets the last image.
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._debug = self.create_publisher(Image, '~/debug_image', latched)
        self._seen = None  # (color message, bgr, found) of the request being answered
        self.get_logger().info(f"Ready: /locate_object (server {self._value('server_url')})")

    def _value(self, name):
        return self.get_parameter(name).value

    def _on_images(self, *images):
        with self._new_images:
            self._images = images
            self._new_images.notify_all()

    def _images_after(self, start):
        """Wait for a color, depth and camera info set taken after start."""
        def fresh():
            return self._images and Time.from_msg(self._images[0].header.stamp) >= start
        with self._new_images:
            if not self._new_images.wait_for(fresh, IMAGE_TIMEOUT_S):
                raise RuntimeError('no new color and aligned depth images from the camera')
            return self._images

    def _on_request(self, request, response):
        name = ' '.join(request.object_name.replace('_', ' ').split())
        begin = time.monotonic()
        self._seen = None
        try:
            if not name:
                raise ValueError('no object given')
            self._locate(name, response)
            response.success = True
            p = response.pose.pose.position
            response.message = (
                f"'{name}' found {np.linalg.norm([p.x, p.y, p.z]):.2f} m from the camera "
                f'(confidence {response.score:.2f}, {time.monotonic() - begin:.1f} s)')
            self.get_logger().info(response.message)
        except (ValueError, RuntimeError, TransformException) as e:
            response.success = False
            response.message = f"'{name}' not located: {e}"
            self.get_logger().warning(response.message)
        self._publish_seen(name, response)
        return response

    def _publish_seen(self, name, response):
        if self._seen is None:
            return
        color, bgr, found = self._seen
        message = response.message
        if response.success:
            s = response.size
            message = f'{name}: {s.x * 100:.1f} x {s.y * 100:.1f} cm, {s.z * 100:.1f} cm high'
        image = overlay(bgr, found, self._value('min_score'), name, message, response.success)
        self._debug.publish(bgr_to_image(image, color.header))

    def _locate(self, name, response):
        color, depth, info = self._images_after(self.get_clock().now())
        if (color.height, color.width) != (depth.height, depth.width):
            raise RuntimeError('the depth image is not aligned to the color one')
        bgr = image_to_bgr(color)
        self._seen = (color, bgr, [])  # shown even if the server does not answer
        found = segment(self._value('server_url'), bgr, name, self._value('server_timeout_s'))
        self._seen = (color, bgr, found)
        found = [(score, mask) for score, mask in found if score >= self._value('min_score')]
        if not found:
            raise ValueError('not in the image')
        if len(found) > 1:
            raise ValueError(f'{len(found)} objects match, describe it better')
        score, mask = found[0]

        stamp = Time.from_msg(color.header.stamp)
        q = self._tf_buffer.lookup_transform(
            self._value('base_frame'), color.header.frame_id, stamp,
            timeout=Duration(seconds=1.0)).transform.rotation
        rotation, position, size = object_pose(
            mask, image_to_depth(depth), np.array(info.k).reshape(3, 3),
            quaternion_to_matrix(q.x, q.y, q.z, q.w))

        response.score = float(score)
        response.pose.header = color.header
        p, o = response.pose.pose.position, response.pose.pose.orientation
        p.x, p.y, p.z = map(float, position)
        response.size.x, response.size.y, response.size.z = map(float, size)
        o.x, o.y, o.z, o.w = map(float, matrix_to_quaternion(rotation))


def main():
    rclpy.init()
    node = ObjectLocator()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
