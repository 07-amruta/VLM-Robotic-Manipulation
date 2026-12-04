import cv2
import numpy as np
import faulthandler
import signal
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data
from perception_msgs.msg import InstanceMask, InstanceMaskArray
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from ultralytics import YOLOE

from perception.ros_utils import ConfiguredNode, run_node


class OpenVocabSegmenter(ConfiguredNode):
    """On-demand producer: segments the best match for a free-text noun in the colour image."""

    def __init__(self):
        super().__init__('open_vocab_segmenter')
        self.bridge = CvBridge()
        self.info = None
        self.noun = None
        self.names = []
        self.vocab = []
        self.model = YOLOE(self.param('ov_model'))
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        img_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(CameraInfo, self.param('color_info_topic'), self.on_info, latest)
        self.create_subscription(Image, self.param('color_topic'), self.on_image, img_qos)
        self.create_subscription(String, 'target_request', self.on_request, latched)
        self.pub = self.create_publisher(InstanceMaskArray, 'instance_masks/target', 10)
        self.create_subscription(String, 'scene_vocab', self.on_vocab, latched)
        self.vocab_pub = self.create_publisher(InstanceMaskArray, 'instance_masks/vocab', 10)

    def on_info(self, msg):
        self.info = msg

    def set_vocabulary(self):
        names = ([self.noun] if self.noun else []) + [v for v in self.vocab if v != self.noun]
        if not names:
            self.names = []
            return
        if names == self.names:
            return
        self.model.set_classes(names, self.model.get_text_pe(names))  # only when the class list changes
        self.names = names

    def on_request(self, msg):
        noun = msg.data.strip()
        if not noun:
            return
        self.noun = noun
        self.set_vocabulary()
        self.get_logger().info(f'target request: {noun!r}')

    def on_vocab(self, msg):
        self.vocab = list(dict.fromkeys(v.strip() for v in msg.data.split(',') if v.strip()))
        self.set_vocabulary()
        self.get_logger().info(f'vocabulary: {self.vocab}')

    def on_image(self, msg):
        self.get_logger().info(
            f'image cb: noun={self.noun!r} info={self.info is not None}', throttle_duration_sec=2.0)
        if not self.names or self.info is None:
            return
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        result = self.model.predict(
            frame, conf=self.param('ov_conf'), device=self.param('yolo_device'),
            retina_masks=True, verbose=False)[0]
        target, vocab = InstanceMaskArray(), InstanceMaskArray()
        for out in (target, vocab):
            out.header.stamp = msg.header.stamp
            out.header.frame_id = self.param('color_frame')
            out.camera_info = self.info
        if result.masks is not None and len(result.boxes):
            conf = result.boxes.conf.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(int)
            for c, name in enumerate(self.names):
                idx = np.flatnonzero(cls == c)
                if not len(idx):
                    continue
                best = int(idx[conf[idx].argmax()])
                for k in (int(i) for i in idx[np.argsort(-conf[idx])]):
                    mask = (result.masks.data[k].cpu().numpy() > 0.5).astype(np.uint8) * 255
                    if self.param('mask_erode_px') > 0:
                        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=self.param('mask_erode_px'))
                    if not mask.any():
                        continue
                    inst = InstanceMask()
                    inst.track_id = len(vocab.instances)
                    inst.class_name = name
                    inst.score = float(conf[k])
                    inst.mask = self.bridge.cv2_to_imgmsg(mask, 'mono8')
                    vocab.instances.append(inst)
                    if k == best and c == 0 and self.noun is not None:
                        target.instances.append(inst)
                        self.get_logger().info(
                            f'{name!r}: score {inst.score:.2f}, mask {int((mask > 0).sum())} px',
                            throttle_duration_sec=2.0)
        if self.noun is not None and not target.instances:
            self.get_logger().info(f'{self.noun!r}: no detection', throttle_duration_sec=2.0)
        if self.vocab:
            self.get_logger().info(
                'vocab: ' + ', '.join(f'{i.class_name} {i.score:.2f}' for i in vocab.instances),
                throttle_duration_sec=2.0)
        self.pub.publish(target)
        self.vocab_pub.publish(vocab)


def main():
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # dump stacks on demand
    run_node(OpenVocabSegmenter)