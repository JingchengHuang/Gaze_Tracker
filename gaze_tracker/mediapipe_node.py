#!/usr/bin/env python3
import os
import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Point
from cv_bridge import CvBridge
from std_msgs.msg import Float32MultiArray

class UltraFaceStrategyNode(Node):
    def __init__(self):
        super().__init__('mediapipe_node')
        
        # --- 策略配置中心 ---
        # 1: 置信度最高 (最像脸的人)
        # 2: 面积最大 (离摄像头最近的人)
        # 3: 距离最近 (盯着上一次看到的那个人，防止眼神乱跳)
        self.STRATEGY = 3  
        
        self.subscription = self.create_subscription(Image, '/camera/image_raw', self.listener_callback, 10)
        self.publisher_ = self.create_publisher(Float32MultiArray, '/target/face_center', 10)
        self.bridge = CvBridge()

        # 记忆变量：存储上一帧的目标中心 [x, y]
        self.last_target = np.array([0.5, 0.5])

        # 加载模型
        model_path = os.path.join(os.path.dirname(__file__), 'version-RFB-320.onnx')
        try:
            self.ort_session = ort.InferenceSession(model_path)
            self.input_name = self.ort_session.get_inputs()[0].name
            self.get_logger().info(f'✅ 感知节点已启动！当前应用策略: {self.STRATEGY}')
        except Exception as e:
            self.get_logger().error(f'❌ 模型加载失败: {e}')

    def listener_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        h, w, _ = frame.shape

        # 1. 图像预处理 (320x240)
        img = cv2.resize(frame, (320, 240))
        img = ((img - 127.0) / 128.0).astype(np.float32)
        img = img.transpose((2, 0, 1))
        img = np.expand_dims(img, axis=0)

        # 2. 推理
        confidences, boxes = self.ort_session.run(None, {self.input_name: img})

        # 3. 初步筛选 (置信度阈值)
        mask = confidences[0][:, 1] > 0.7
        valid_boxes = boxes[0][mask]
        valid_confs = confidences[0][mask, 1]

        if len(valid_boxes) > 0:
            target_idx = 0 # 默认指向第一个

            # --- 核心决策逻辑：三选一 ---
            
            # 策略 1: 置信度最高
            if self.STRATEGY == 1:
                target_idx = np.argmax(valid_confs)

            # 策略 2: 面积最大 (计算 w * h)
            elif self.STRATEGY == 2:
                widths = valid_boxes[:, 2] - valid_boxes[:, 0]
                heights = valid_boxes[:, 3] - valid_boxes[:, 1]
                areas = widths * heights
                target_idx = np.argmax(areas)

            # 策略 3: 离上一个目标中心最近 (欧氏距离)
            elif self.STRATEGY == 3:
                centers = np.zeros((len(valid_boxes), 2))
                centers[:, 0] = (valid_boxes[:, 0] + valid_boxes[:, 2]) / 2.0
                centers[:, 1] = (valid_boxes[:, 1] + valid_boxes[:, 3]) / 2.0
                # 计算所有当前中心与 self.last_target 的距离
                distances = np.linalg.norm(centers - self.last_target, axis=1)
                target_idx = np.argmin(distances)

            # 提取最终选中的目标
            best_box = valid_boxes[target_idx]
            cx = (best_box[0] + best_box[2]) / 2.0
            cy = (best_box[1] + best_box[3]) / 2.0
            
            # 计算人脸的特征尺寸 (取宽高中较大的一项，作为距离计算的依据)
            norm_width = best_box[2] - best_box[0]
            norm_height = best_box[3] - best_box[1]
            face_size = max(norm_width, norm_height)
            
            # 更新记忆 (用于策略 3)
            self.last_target = np.array([cx, cy])

            # 4. 发布结果给决策节点 (使用 Float32MultiArray)
            # 数组定义: [x坐标, y坐标, 置信度, 人脸特征尺寸]
            msg_array = Float32MultiArray()
            msg_array.data = [
                float(cx), 
                float(cy), 
                float(valid_confs[target_idx]), 
                float(face_size)
            ]
            self.publisher_.publish(msg_array)

            # 1. 先画所有的绿框（跳过当前的目标）
            for i, box in enumerate(valid_boxes):
                if i != target_idx:
                    cv2.rectangle(frame, (int(box[0]*w), int(box[1]*h)), (int(box[2]*w), int(box[3]*h)), (0, 255, 0), 1)

            # 2. 最后单独画红框，确保它永远在最上层
            if len(valid_boxes) > 0:
                b = valid_boxes[target_idx]
                cv2.rectangle(frame, (int(b[0]*w), int(b[1]*h)), (int(b[2]*w), int(b[3]*h)), (0, 0, 255), 3)
        
        cv2.imshow('UltraFace Tracking (Red is Target)', frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = UltraFaceStrategyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()