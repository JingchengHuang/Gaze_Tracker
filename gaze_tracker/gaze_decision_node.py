#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import time
import numpy as np
import math

# 导入我们的数学与控制模块
from .target_kf import TargetKalmanFilter3D_Pixel
from .geometry_mapper import pixel_to_virtual_3d
from .bio_controller import BioPursuitParams, BioSmoothPursuitController

class GazeDecisionNode(Node):
    def __init__(self):
        super().__init__('gaze_decision_node')
        
        # 1. ROS 通讯接口
        self.subscription = self.create_subscription(
            Float32MultiArray, '/target/face_center', self.vision_callback, 10)
            
        # 🌟 新增：发布最终的电机偏角命令
        self.motor_pub = self.create_publisher(Float32MultiArray, '/servo/commands', 10)
        
        # 2. 实例化感知滤波器
        self.kf = TargetKalmanFilter3D_Pixel(process_noise=0.05, measurement_noise=0.2)
        
        # 3. 🌟 新增：实例化仿生运动控制器
        # 定义眼睛中心相对于脖子转轴的物理偏置 (单位：米)
        # 例如：眼睛在脖子上前方 10cm 处
        rHE_base = np.array([0.05, 0.0, 0.10]) 
        
        # 定义电机的物理安全限位 (弧度)
        eye_limits = {
            "yaw": [math.radians(-30), math.radians(30)],
            "pitch": [math.radians(-20), math.radians(20)]
        }
        head_limits = {
            "yaw": [math.radians(-50), math.radians(50)],
            "pitch": [math.radians(-30), math.radians(30)],
            "roll": [math.radians(-15), math.radians(15)]
        }
        self.bio_controller = BioSmoothPursuitController(
            rHE_base=rHE_base, eye_limit=eye_limits, head_limit=head_limits
        )
        
        # 4. 🌟 新增：维护机器人自身的“本体感觉” (Proprioception)
        # 必须记录机器人当前处于什么角度，才能进行下一步的分配
        self.current_thetaE = np.array([0.0, 0.0])       # [yaw, pitch]
        self.current_thetaH = np.array([0.0, 0.0, 0.0])  # [yaw, pitch, roll]
        
        # 5. 状态机变量
        self.state = "AFK"
        self.last_msg_time = time.time()
        self.last_pos = np.array([0.5, 0.5])
        self.lost_timeout = 0.5      
        self.jump_threshold = 0.3    
        self.lookahead_time = 0.1    

        # 50Hz 控制循环
        self.timer_dt = 0.02
        self.timer = self.create_timer(self.timer_dt, self.control_loop)
        
        self.get_logger().info('✅ 决策与规划节点全面启动！Bio-Controller 待命中。')

    def vision_callback(self, msg):
        """视觉回调只负责：过滤噪点、更新状态机 (与之前完全一致)"""
        now = time.time()
        dt = now - self.last_msg_time
        self.last_msg_time = now
        
        cx, cy, conf, size = msg.data[0], msg.data[1], msg.data[2], msg.data[3]
        current_z = np.array([cx, cy, size])
        current_xy = np.array([cx, cy])
        
        if self.state == "AFK":
            self.kf.reset(current_z)
            # 目标重获时，重置生物控制器的生理状态（比如清除延迟缓存）
            self.bio_controller.reset() 
            self.state = "TRACKING"
            
        elif self.state == "TRACKING":
            distance = np.linalg.norm(current_xy - self.last_pos)
            if distance > self.jump_threshold:
                self.kf.reset(current_z)
                self.bio_controller.reset() # 发生跳变也重置控制器
            else:
                pos, vel = self.kf.update(current_z, dt)
        
        self.last_pos = current_xy

    def control_loop(self):
        """同步循环：预测 -> 3D映射 -> 眼颈分配/衰减回正 -> 统一发布"""
        now = time.time()
        
        # 1. 超时判定：如果太久没收到视觉回调，切入待机模式
        if now - self.last_msg_time > self.lost_timeout and self.state == "TRACKING":
            self.state = "AFK"
            self.kf.is_initialized = False
            self.get_logger().info('💤 目标丢失超时，切入待机模式，准备平滑回正...')
            
        # 2. 状态机行为分支
        if self.state == "TRACKING":
            # --- 追踪逻辑 ---
            # 拿到平滑预测的 2D 点和尺寸
            future_z = self.kf.predict_lookahead(self.lookahead_time)
            
            # 映射到虚拟物理 3D 空间 (此时由于 geometry_mapper 的修改，坐标系已是：X向前，Y向左，Z向上)
            target_3d_cam = pixel_to_virtual_3d(
                future_z[0], future_z[1], future_z[2], 
                fov_h_deg=60.0, fov_v_deg=45.0
            )
            
            # 物理视差补偿：将相机坐标系转换到脖子(Base)坐标系
            rHE_base = np.array([0.05, 0.0, 0.10]) 
            target_3d_base = target_3d_cam + rHE_base
            
            # 核心：调用生物控制律进行眼颈分配
            next_thetaE, next_thetaH = self.bio_controller.step(
                thetaE = self.current_thetaE,
                thetaH = self.current_thetaH,
                pT_next = target_3d_base,
                dt = self.timer_dt
            )
            
            # 更新机器人的本体状态（开环控制下发）
            self.current_thetaE = next_thetaE
            self.current_thetaH = next_thetaH
            
        elif self.state == "AFK":
            # --- 仿生指数衰减回正逻辑 ---
            # 设定时间常数：tau 越小，回正越快
            tau_eye = 0.2   # 眼睛质量轻，约 0.2 秒快速回到中心
            tau_head = 0.8  # 脖子质量大，约 0.8 秒缓慢平滑回正
            
            # 计算这一帧的衰减比例 (dt / tau)
            alpha_eye = np.clip(self.timer_dt / tau_eye, 0.0, 1.0)
            alpha_head = np.clip(self.timer_dt / tau_head, 0.0, 1.0)
            
            # 应用一阶低通滤波 (向 0.0 衰减)
            self.current_thetaE = self.current_thetaE * (1.0 - alpha_eye)
            self.current_thetaH = self.current_thetaH * (1.0 - alpha_head)
            
            # 消除浮点数极小值导致的无意义微动 (微观死区)
            if np.linalg.norm(self.current_thetaE) < 1e-4:
                self.current_thetaE = np.zeros(2)
            if np.linalg.norm(self.current_thetaH) < 1e-4:
                self.current_thetaH = np.zeros(3)

        # 3. 统一发布：无论在 TRACKING 还是 AFK 状态，都持续给舵机下发最新的期望角度
        # 这保证了电机始终有 PWM 信号维持力矩，不会出现掉电“软脖子”的情况
        cmd_msg = Float32MultiArray()
        # 结构: [eye_yaw, eye_pitch, head_yaw, head_pitch, head_roll]
        cmd_msg.data = [
            float(math.degrees(self.current_thetaE[0])),
            float(math.degrees(self.current_thetaE[1])),
            float(math.degrees(self.current_thetaH[0])),
            float(math.degrees(self.current_thetaH[1])),
            float(math.degrees(self.current_thetaH[2]))
        ]
        self.motor_pub.publish(cmd_msg)

def main(args=None):
    rclpy.init(args=args)
    node = GazeDecisionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()