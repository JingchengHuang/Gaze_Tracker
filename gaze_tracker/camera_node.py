#!/usr/bin/env python3

# check the camera no:
# sudo apt install v4l-utils -y
# v4l2-ctl --list-devices

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2

class CameraNode(Node):
    def __init__(self):
        # 初始化节点名称为 'camera_node'
        super().__init__('camera_node')
        
        # 1. 创建发布者：发布话题名为 '/camera/image_raw'，消息类型为 Image，队列长度 10
        self.publisher_ = self.create_publisher(Image, '/camera/image_raw', 10)
        
        # 2. 初始化 OpenCV 摄像头。数字 0 代表默认摄像头（笔记本自带或第一个USB摄像头）
        self.cap = cv2.VideoCapture(4)
        
        # 3. 初始化 CvBridge。这是沟通 OpenCV(图像矩阵) 和 ROS2(Image消息) 的核心桥梁
        self.bridge = CvBridge()
        
        # 4. 创建定时器：设定为 30 FPS（即每 1/30 秒触发一次回调函数去抓图）
        timer_period = 1.0 / 30.0 
        self.timer = self.create_timer(timer_period, self.timer_callback)
        
        self.get_logger().info('摄像头节点已启动，正在以 30Hz 频率发布图像...')

    def timer_callback(self):
        # 从摄像头读取一帧画面
        ret, frame = self.cap.read()
        
        if ret:
            # --- 智能兼容(黑白/彩色)逻辑 ---
            # 检查图像通道数。如果 shape 只有两个值(高, 宽)，说明是单通道黑白图
            if len(frame.shape) == 2:
                # 方案 A：把黑白图转为三通道(BGR)伪彩色，这样后面算法不容易报错
                self.get_logger().info('摄像头为黑白图像，请注意...')
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                encoding = 'bgr8'
            else:
                frame_bgr = frame
                encoding = 'bgr8'

            # --- 本地调试代码 ---
            # cv2.imshow('Camera Debug View', frame)
            # cv2.waitKey(1)  # 这句必须有，否则画面会卡死刷新不出来

            # 将 OpenCV 格式的 BGR 图像转换为 ROS 2 的 Image 消息
            msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
            # 发布消息
            self.publisher_.publish(msg)
        else:
            self.get_logger().warn('无法从摄像头读取画面，请检查摄像头是否被占用！')

    def destroy_node(self):
        # 当节点被关闭时（比如按 Ctrl+C），安全释放摄像头资源
        self.get_logger().info('正在关闭摄像头...')
        self.cap.release()
        super().destroy_node()

def main(args=None):
    # 初始化 ROS 2 接口
    rclpy.init(args=args)
    
    # 实例化我们的摄像头节点
    camera_node = CameraNode()
    
    try:
        # 保持节点运行，持续监听定时器
        rclpy.spin(camera_node)
    except KeyboardInterrupt:
        # 捕捉 Ctrl+C 中断信号，平滑退出
        pass
    finally:
        # 清理节点和 ROS 2 通信上下文
        camera_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()