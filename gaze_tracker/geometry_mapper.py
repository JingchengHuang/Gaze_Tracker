#!/usr/bin/env python3
import numpy as np
import math

def pixel_to_virtual_3d(x, y, face_size, fov_h_deg=60.0, fov_v_deg=45.0, ref_size_at_1m=0.2):
    """
    将 2D 像素坐标和人脸尺寸转换为 3D 虚拟物理坐标，用于驱动仿生 3D 控制器。
    
    参数:
        x, y: 归一化的像素坐标 (0.0 ~ 1.0)
        face_size: 归一化的人脸特征尺寸 (0.0 ~ 1.0)
        fov_h_deg: 摄像头水平视场角 (度)
        fov_v_deg: 摄像头垂直视场角 (度)
        ref_size_at_1m: 经验常数，当人脸在这个尺寸时，认为距离机器人 1 米。
    
    返回:
        np.array([X, Y, Z]): 虚拟 3D 空间坐标 (单位: 米)
    """
    # 1. 深度推算 (面积越大，距离越近)
    # 加上 0.01 防止除以 0 导致系统崩溃
    safe_size = max(0.01, face_size)
    Z = ref_size_at_1m / safe_size
    
    # 防止目标离得不可思议的近或远（物理限幅：0.2米 到 5.0米）
    Z = np.clip(Z, 0.2, 5.0)
    
    # 2. 图像平面中心化 (-1.0 到 1.0，向右/向下为正)
    dx = (x - 0.5) * 2.0
    dy = (y - 0.5) * 2.0
    
    # 3. 视场角转换为弧度
    fov_h_rad = math.radians(fov_h_deg)
    fov_v_rad = math.radians(fov_v_deg)
    
    # 4. 针孔反投影 (相机坐标系: X_cam为右, Y_cam为下, Z为前)
    X_cam = Z * dx * math.tan(fov_h_rad / 2.0)
    Y_cam = Z * dy * math.tan(fov_v_rad / 2.0)
    
    # 5. 坐标系转换 (转为机器人 Base 坐标系: X为前, Y为左, Z为上)
    X_base = Z         # 相机的深度(前) -> 机器人的 X(前)
    Y_base = -X_cam    # 相机的 X(右) -> 机器人的 -Y(左为正，所以右加负号)
    Z_base = -Y_cam    # 相机的 Y(下) -> 机器人的 -Z(上为正，所以下加负号)
    
    return np.array([X_base, Y_base, Z_base])