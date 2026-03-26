#!/usr/bin/env python3
import numpy as np

class TargetKalmanFilter3D_Pixel:
    """
    追踪 [x, y, size] 及其变化率的滤波器。
    用于抹平视觉检测的物理抖动和距离(尺寸)的跳变。
    """
    def __init__(self, process_noise=0.05, measurement_noise=0.1):
        # 状态向量 [x, y, s, vx, vy, vs]
        self.x = np.zeros(6)
        self.P = np.eye(6) * 1.0
        
        # 观测矩阵 (只能看到 x, y, s)
        self.H = np.zeros((3, 6))
        self.H[0, 0] = 1; self.H[1, 1] = 1; self.H[2, 2] = 1
        
        # self.Q = np.eye(6) * process_noise
        # 现在我们要“区别对待”：
        self.Q = np.zeros((6, 6))
        
        # 1. 针对 XY 平面移动 (x, y, vx, vy) -> 允许目标快速移动 (Q 给大一点)
        self.Q[0, 0] = 0.1   # x
        self.Q[1, 1] = 0.1   # y
        self.Q[3, 3] = 0.1   # vx
        self.Q[4, 4] = 0.1   # vy
        
        # 2. 针对深度/尺寸变化 (s, vs) -> 假设人类不会瞬移，极其抗拒突变 (Q 给极小)
        self.Q[2, 2] = 0.001 # size (让滤波器像一块石头一样迟钝)
        self.Q[5, 5] = 0.001 # vs


        self.R = np.eye(3) * measurement_noise
        self.is_initialized = False

    def reset(self, initial_z):
        # initial_z 为 [x, y, size]
        self.x = np.array([initial_z[0], initial_z[1], initial_z[2], 0.0, 0.0, 0.0])
        self.P = np.eye(6) * 1.0
        self.is_initialized = True

    def update(self, z, dt):
        if not self.is_initialized:
            self.reset(z)
            return self.x[:3], self.x[3:]

        # 预测阶段
        F = np.eye(6)
        F[0, 3] = dt; F[1, 4] = dt; F[2, 5] = dt
        
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + self.Q

        # 更新阶段
        y = z - (self.H @ x_pred)
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        self.x = x_pred + K @ y
        self.P = (np.eye(6) - K @ self.H) @ P_pred

        return self.x[:3], self.x[3:]

    def predict_lookahead(self, lookahead_time):
        """预测未来时刻的 [x, y, size]"""
        if not self.is_initialized:
            return np.array([0.5, 0.5, 0.2])
            
        future_x = self.x[0] + self.x[3] * lookahead_time
        future_y = self.x[1] + self.x[4] * lookahead_time
        future_s = self.x[2] + self.x[5] * lookahead_time
        
        # 物理界限裁剪
        future_x = np.clip(future_x, 0.0, 1.0)
        future_y = np.clip(future_y, 0.0, 1.0)
        future_s = np.clip(future_s, 0.01, 1.0) # 尺寸不能小于 0.01
        
        return np.array([future_x, future_y, future_s])