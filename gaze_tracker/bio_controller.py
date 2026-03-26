#!/usr/bin/env python3
import math
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import Optional

# ==========================================
# 基础数学与 SO(3) 李代数工具库 (解耦自原框架)
# ==========================================

def normalize(v: np.ndarray, eps=1e-8) -> np.ndarray:
    """向量归一化"""
    norm = np.linalg.norm(v)
    return v / norm if norm > eps else v

def sat(v, max_val: float):
    """饱和限幅函数 (支持标量和向量)"""
    if isinstance(v, (float, int)):
        return max(min(v, max_val), -max_val)
    norm = np.linalg.norm(v)
    return v * (max_val / norm) if norm > max_val else v

def rate_limit(v, v_prev, max_rate, dt):
    """变化率限制 (防止加速度过大)"""
    dv = v - v_prev
    dv_clamped = sat(dv, max_rate * dt)
    return v_prev + dv_clamped

def vec_to_yaw_pitch(v: np.ndarray) -> np.ndarray:
    """将方向向量转换为 Yaw, Pitch (假设 X 为前, Y 为左, Z 为上)"""
    x, y, z = v[0], v[1], v[2]
    yaw = math.atan2(y, x)
    pitch = math.atan2(-z, math.hypot(x, y))
    return np.array([yaw, pitch], dtype=float)

def donder_roll(yaw: float, pitch: float, B: float) -> float:
    """Donders' Law / Listing's Law 近似：计算眼球自然滚转角"""
    return -B * yaw * pitch

def rot_zy(yaw: float, pitch: float) -> np.ndarray:
    """计算 Rz(yaw) * Ry(pitch) 的旋转矩阵"""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return Rz @ Ry

def rot_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """计算 Rz(yaw) * Ry(pitch) * Rx(roll) 的旋转矩阵"""
    cr, sr = math.cos(roll), math.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rot_zy(yaw, pitch) @ Rx

def euler_zyx_from_R(R: np.ndarray) -> np.ndarray:
    """从旋转矩阵提取 ZYX 欧拉角 (Yaw, Pitch, Roll)"""
    yaw = math.atan2(R[1, 0], R[0, 0])
    pitch = math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))
    roll = math.atan2(R[2, 1], R[2, 2])
    return np.array([yaw, pitch, roll], dtype=float)

def exp_so3(w: np.ndarray) -> np.ndarray:
    """罗德里格斯公式：李代数 so(3) 映射到李群 SO(3) 旋转矩阵"""
    theta = np.linalg.norm(w)
    if theta < 1e-8:
        return np.eye(3)
    axis = w / theta
    K = np.array([[0, -axis[2], axis[1]], 
                  [axis[2], 0, -axis[0]], 
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * (K @ K)

def logmap_from_two_unit_vectors(v1: np.ndarray, v2: np.ndarray, eps=1e-8) -> np.ndarray:
    """计算将单位向量 v1 旋转到 v2 的最小旋转向量 (轴角表示)"""
    v1 = normalize(v1)
    v2 = normalize(v2)
    cross_prod = np.cross(v1, v2)
    sin_theta = np.linalg.norm(cross_prod)
    cos_theta = np.dot(v1, v2)
    theta = math.atan2(sin_theta, cos_theta)
    if sin_theta < eps:
        return np.zeros(3)
    return (theta / sin_theta) * cross_prod

# ==========================================
# 核心控制器代码 (你在上文中提供的开源代码，已对齐依赖)
# ==========================================

@dataclass
class BioPursuitParams:
    T_LAT: float = 0.15 
    T_OL: float = 0.10  
    T_RESET: float = 0.10  
    tau_g: float = 0.25  

    Kp: float = 1.6  
    Kv: float = 0.35  
    visual_delay: float = 0.10

    flip_dot_th: float = 0.2
    flip_norm_th: float = 0.5  

    th0: float = math.radians(10.0)
    th1: float = math.radians(25.0)
    tau_h: float = 0.6  
    head_delay: float = 0.0  

    B_donder: float = 0.3
    tau_roll: float = 1.2
    beta_reset: float = 0.5

    vG_max: float = 3.0  
    omega_fb_p_max: float = 0.6  
    omega_fb_v_max: float = 0.6  

    vE_max: float = math.radians(120.0)  
    aE_max: float = math.radians(800.0)  

    vH_max: float = math.radians(60.0)  
    aH_max: float = math.radians(300.0)  

    vR_max: float = math.radians(10.0)  
    aR_max: float = math.radians(60.0)  

class BioSmoothPursuitController:
    def __init__(
        self,
        rHE_base: np.ndarray,
        eye_limit: dict,
        head_limit: dict,
        params: BioPursuitParams | None = None,
        # params: Optional[BioPursuitParams] = None, # 兼容工控机的python3.8
    ):
        """
        rHE_base: 头坐标系下（脖子转心->眼中心）偏置向量 (3,)
        eye_limit: {"yaw":[min,max], "pitch":[min,max]}
        head_limit: {"yaw":[min,max], "pitch":[min,max], "roll":[min,max]}
        """
        self.rHE = np.asarray(rHE_base, dtype=float).reshape(
            3,
        )
        self.eye_limit = eye_limit
        self.head_limit = head_limit
        self.p = params if params is not None else BioPursuitParams()

        self.reset()

    def reset(self):
        # 分期状态
        self.phase = "LATENCY"
        self.t_lat_left = self.p.T_LAT
        self.t_ol_left = self.p.T_OL
        self.t_reset_left = 0.0

        # 方向缓存
        self.g_prev_des = None
        self.g_cur_prev = None
        self.g_cmd_prev = None

        # 角速度缓存
        self.omegaG_cmd_prev = np.zeros(3, dtype=float)
        self.omegaG_des_prev = np.zeros(3, dtype=float)

        self.omegaH_prev = np.zeros(3, dtype=float)
        self.eyeVel_prev = np.zeros(2, dtype=float)

        # 误差延迟缓存：按“时间戳”取延迟值（而不是按步数）
        # e_buf 内每个元素为 (t, e)；t 是控制器内部累计时间（秒）
        self._t = 0.0
        self.e_buf = deque(maxlen=64)
        self.e_buf.append((0.0, np.zeros(3, dtype=float)))

    def _get_delayed_error(self) -> np.ndarray:
        """返回约 visual_delay 秒之前的误差向量（若不足则返回最旧值）。"""
        target_t = self._t - float(self.p.visual_delay)
        if target_t <= 0.0 or len(self.e_buf) == 0:
            return self.e_buf[0][1].copy()

        # e_buf 时间戳单调递增；找最后一个 t <= target_t 的样本
        delayed = self.e_buf[0][1]
        for ti, ei in self.e_buf:
            if ti <= target_t:
                delayed = ei
            else:
                break
        return delayed.copy()

    def _clamp_eye(self, thetaE: np.ndarray) -> np.ndarray:
        yaw = float(
            np.clip(thetaE[0], self.eye_limit["yaw"][0], self.eye_limit["yaw"][1])
        )
        pitch = float(
            np.clip(thetaE[1], self.eye_limit["pitch"][0], self.eye_limit["pitch"][1])
        )
        return np.array([yaw, pitch], dtype=float)

    def _clamp_head(self, thetaH: np.ndarray) -> np.ndarray:
        yaw = float(
            np.clip(thetaH[0], self.head_limit["yaw"][0], self.head_limit["yaw"][1])
        )
        pitch = float(
            np.clip(thetaH[1], self.head_limit["pitch"][0], self.head_limit["pitch"][1])
        )
        roll = float(
            np.clip(thetaH[2], self.head_limit["roll"][0], self.head_limit["roll"][1])
        )
        return np.array([yaw, pitch, roll], dtype=float)

    def step(
        self,
        thetaE: np.ndarray,
        thetaH: np.ndarray,
        pT_next: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        在一个“控制tick”（推荐10Hz）内计算下一步 eye/head 角度命令。
        注意：dt 使用真实秒（不再用计数换算）。

        thetaE: (2,) 当前眼yaw/pitch
        thetaH: (3,) 当前头yaw/pitch/roll
        pT_next: (3,) 预测到下一步的目标三维点（基座系）
        dt: 本次控制tick时间间隔（秒）
        """
        dt = float(max(1e-3, dt))
        # 控制器内部累计时间（用于延迟误差取样）
        self._t += dt
        thetaE = np.asarray(thetaE, dtype=float).reshape(
            2,
        )
        thetaH = np.asarray(thetaH, dtype=float).reshape(
            3,
        )
        pT_next = np.asarray(pT_next, dtype=float).reshape(
            3,
        )

        # === Step 0: 当前gaze方向 g_cur，用于闭环误差与ωG_est ===
        # 解释：
        #   - gaze 在这里指“眼光轴/视线方向”的单位向量（{B}基座系）。
        #   - g_cur 由头旋转 RH 与眼相对头旋转 RE 共同决定：g_cur = RH * RE * x_axis。
        #   - 注意：此处不需要 rHE（眼中心偏置），因为我们在算的是“方向”，不是“从眼中心指向目标的连线”。
        RH = rot_zyx(thetaH[0], thetaH[1], thetaH[2])
        RE = rot_zy(thetaE[0], thetaE[1])
        x_axis = np.array([1.0, 0.0, 0.0], dtype=float)
        g_cur = RH @ (RE @ x_axis)
        # g_cur：当前实际光轴方向（{B}系单位向量），包含头动贡献（RH）与眼动贡献（RE）。

        if self.g_cur_prev is None:
            self.g_cur_prev = g_cur.copy()

        phi_est = logmap_from_two_unit_vectors(
            normalize(self.g_cur_prev), normalize(g_cur), eps=1e-8
        )
        # phi_est：把上一帧光轴方向 g_cur_prev 旋转到当前 g_cur 的“最小旋转”轴角向量（幅值=角度rad，方向=旋转轴）。
        omegaG_est = phi_est / dt
        # omegaG_est：实际 gaze 角速度估计（{B}系）。由于 g_cur 包含 RH*RE，因此该估计天然包含“头+眼”的合成贡献。
        self.g_cur_prev = normalize(g_cur).copy()

        # === Step A (Improved): 预测眼中心 pE_pred 与期望方向 g_des0 ===
        # 背景：
        #   目标点在有限距离时，头部旋转会通过眼中心平移(pE = RH*rHE)改变“眼→目标”的期望方向（视差）。
        #   若仅用当前 pE(k) 计算 g_des0，则 omegaG_des 会忽略“下一控制周期内头部运动”带来的部分方向变化。
        # 做法：
        #   用上一控制tick记录的头角速度 self.omegaH_prev（头坐标系/body frame）做一阶预测：
        #       RH_pred ≈ RH * ExpSO3(omegaH_prev * dt)
        #       pE_pred = RH_pred * rHE
        #   然后用 pE_pred 计算 g_des0。
        # 说明：
        #   1) 该预测只用于更准确地估计期望 gaze 角速度 omegaG_des 与闭环误差方向。
        #   2) 最终输出命令仍会在 Step H 中用“头命令姿态”再次重算 pE_cmd 与 g_des_cmd，确保几何上精确 look-at。
        RH_pred = RH @ exp_so3(self.omegaH_prev * dt)
        pE_pred = RH_pred @ self.rHE
        g_des0 = normalize(pT_next - pE_pred)
        if self.g_prev_des is None:
            self.g_prev_des = g_des0.copy()

        # === Step B: LogMap 得到期望gaze角速度 ωG_des ===
        # 解释：
        #   - omegaG_des 是“整体 gaze 在空间里应该转多快”的参考（不是眼角速度）。
        #   - 它来自期望方向 g_des 的离散变化：LogMap(g_prev_des -> g_des0)/dt。
        #   - 头/眼各自承担多少由后续 StepE 的分配规则决定。
        phi_des = logmap_from_two_unit_vectors(
            normalize(self.g_prev_des), normalize(g_des0), eps=1e-8
        )
        # phi_des：期望方向从上一帧 g_prev_des 变化到当前 g_des0 的轴角向量。
        omegaG_des = phi_des / dt
        # omegaG_des：期望 gaze 角速度（{B}系）。用于分期状态机生成 omegaG_cmd。
        self.g_prev_des = g_des0.copy()

        # === Step C: 延迟方向误差缓存 e = g_cur × g_des0 ===
        # 解释：
        #   - 方向误差用于闭环：让实际光轴方向 g_cur 对齐期望方向 g_des0。
        #   - 为避免小角度近似在大角度时饱和，本实现用 LogMap(g_cur -> g_des0) 作为误差向量（幅值=角度rad）。
        #   - e_buf 按时间戳缓存误差，_get_delayed_error() 按 visual_delay(秒) 取“延迟误差”，更稳也更贴近视觉处理延迟。
        # e_gaze = np.cross(normalize(g_cur), normalize(g_des0))
        e_gaze = logmap_from_two_unit_vectors(
            normalize(g_cur), normalize(g_des0), eps=1e-8
        )
        self.e_buf.append((self._t, e_gaze.copy()))
        e_delayed = self._get_delayed_error()

        # === Step D: 分期状态机，生成 ωG_cmd（子步跨阶段补偿 + 本tick内时间积分平均） ===
        # 目的：
        #   1) 控制tick通常是10Hz(dt≈0.1s)，若直接“每tick只更新一次phase”，会把 T_LAT / T_OL 等时长量化成0.1s的倍数。
        #      这里采用“子步跨阶段补偿”：将本次 dt 拆分为若干子段 d，阶段剩余时间不足则先用完并切换继续更新。
        #   2) 若本tick内跨阶段（例如 latency剩0.02s + open-loop 0.08s），角速度 ω(t) 在同一tick内会发生阶段性变化。
        #      如果直接用“末端 ω”乘以 dt，会把 open-loop/closed-loop 的速度错误地作用到 latency 的那一小段时间上，导致位移偏大。
        #      因此在本实现中，我们在子步推进时累积 ∫ω(t)dt，并输出等效平均角速度：
        #          ωG_cmd_out = (∫ω dt) / dt
        #      这样后续用 ωG_cmd_out * dt 做离散积分，等价于分段积分的精确总位移（同时仍保持10Hz一次命令的现实约束）。
        omega = self.omegaG_cmd_prev.copy()  # 本tick内“瞬时”ω，会随阶段更新
        omega_int = np.zeros(3, dtype=float)  # 累积 ∫ω dt
        dt_total = float(dt)
        dt_rem = dt_total
        reset_scaled = False

        # 小阈值避免浮点残差导致死循环
        while dt_rem > 1e-9:
            if self.phase == "LATENCY":
                # 潜伏期：保持上一命令（或非常缓慢变化），直到 t_lat_left 用完
                d = min(dt_rem, max(0.0, self.t_lat_left))
                omega_int += omega * d

                self.t_lat_left -= d
                dt_rem -= d

                if self.t_lat_left <= 0.0:
                    # 切换到 open-loop
                    self.phase = "OPEN_LOOP"
                    self.t_ol_left = self.p.T_OL
                continue

            if self.phase == "OPEN_LOOP":
                # open-loop：主要前馈，反馈权重低；这里用一阶低通跟随 omegaG_des
                d = min(dt_rem, max(0.0, self.t_ol_left))
                omega_old = omega.copy()

                alpha = d / self.p.tau_g
                omega = omega + alpha * (omegaG_des - omega)
                omega = sat(omega, self.p.vG_max)

                # 用梯形积分近似该子段的 ∫ω dt（比用末端值更准确）
                omega_int += 0.5 * (omega_old + omega) * d

                self.t_ol_left -= d
                dt_rem -= d

                if self.t_ol_left <= 0.0:
                    self.phase = "CLOSED"
                continue

            if self.phase == "CLOSED":
                # closed-loop：前馈 + 延迟方向误差反馈 + 速度误差反馈
                d = dt_rem  # CLOSED 阶段用完本次剩余时间即可
                omega_old = omega.copy()

                alpha = d / self.p.tau_g
                omega_ff = omega + alpha * (omegaG_des - omega)

                omega_fb_p = sat(self.p.Kp * e_delayed, self.p.omega_fb_p_max)
                omega_fb_v = sat(
                    self.p.Kv * (omegaG_des - omegaG_est), self.p.omega_fb_v_max
                )

                omega = sat(omega_ff + omega_fb_p + omega_fb_v, self.p.vG_max)

                # 该子段同样用梯形积分
                omega_int += 0.5 * (omega_old + omega) * d
                dt_rem = 0.0

                # 方向突变 -> RESET（下一tick开始执行RESET即可）
                if (
                    float(np.dot(omegaG_des, self.omegaG_des_prev)) < self.p.flip_dot_th
                ) and (float(np.linalg.norm(omegaG_des)) > self.p.flip_norm_th):
                    self.phase = "RESET"
                    self.t_reset_left = self.p.T_RESET
                continue

            if self.phase == "RESET":
                # RESET：短暂软化，之后回到 OPEN_LOOP
                d = min(dt_rem, max(0.0, self.t_reset_left))

                # 软化只需在进入RESET时做一次（本次step内可能跨阶段，因此用标志位）
                if not reset_scaled:
                    omega = self.p.beta_reset * self.omegaG_cmd_prev
                    reset_scaled = True

                omega_int += omega * d

                self.t_reset_left -= d
                dt_rem -= d

                if self.t_reset_left <= 0.0:
                    self.phase = "OPEN_LOOP"
                    self.t_ol_left = self.p.T_OL
                continue

            # fallback：未知phase，保持（并把剩余时间按常值omega积分）
            omega_int += omega * dt_rem
            dt_rem = 0.0
            break

        # 本tick输出等效平均角速度（用于后续分配/积分，避免跨阶段位移偏大）
        if dt_total > 1e-9:
            omegaG_cmd = sat(omega_int / dt_total, self.p.vG_max)
        else:
            omegaG_cmd = omega.copy()

        # 内部状态保存“末端瞬时omega”（用于下一tick连续性）
        self.omegaG_des_prev = omegaG_des.copy()
        self.omegaG_cmd_prev = omega.copy()

        # === Step E: 眼-头分配（yaw/pitch） ===
        omegaG_body = RH.T @ omegaG_cmd

        g_head0 = RH.T @ g_des0
        thetaE_pred = vec_to_yaw_pitch(g_head0)

        # gating
        w_yaw = float(
            np.clip(
                (abs(thetaE_pred[0]) - self.p.th0)
                / max(1e-6, (self.p.th1 - self.p.th0)),
                0.0,
                1.0,
            )
        )
        w_pitch = float(
            np.clip(
                (abs(thetaE_pred[1]) - self.p.th0)
                / max(1e-6, (self.p.th1 - self.p.th0)),
                0.0,
                1.0,
            )
        )

        omegaH_yaw = w_yaw * omegaG_body[2] + (thetaE[0] / self.p.tau_h)
        omegaH_pitch = w_pitch * omegaG_body[1] + (thetaE[1] / self.p.tau_h)

        # === Step F: Donders roll（姿态选择，低带宽） ===
        yaw_tmp = float(thetaH[0] + omegaH_yaw * dt)
        pitch_tmp = float(thetaH[1] + omegaH_pitch * dt)
        roll_des = donder_roll(yaw_tmp, pitch_tmp, self.p.B_donder)
        roll_des = float(
            np.clip(roll_des, self.head_limit["roll"][0], self.head_limit["roll"][1])
        )

        omegaH_roll = (roll_des - float(thetaH[2])) / self.p.tau_roll
        omegaH_roll = float(np.clip(omegaH_roll, -self.p.vR_max, self.p.vR_max))

        # === Step G: head ω 限幅/限加速度 + SO(3)积分 ===
        omegaH_body = np.array([omegaH_roll, omegaH_pitch, omegaH_yaw], dtype=float)
        omegaH_body = sat(omegaH_body, self.p.vH_max)

        # roll单独加速度限幅（更保守）
        omegaH_body_rl = omegaH_body.copy()
        omegaH_body_rl[0] = float(
            rate_limit(
                np.array([omegaH_body[0]]),
                np.array([self.omegaH_prev[0]]),
                self.p.aR_max,
                dt,
            )[0]
        )
        # yaw/pitch用aH_max
        omegaH_body_rl[1:] = rate_limit(
            omegaH_body[1:], self.omegaH_prev[1:], self.p.aH_max, dt
        )

        self.omegaH_prev = omegaH_body_rl.copy()

        RH_cmd = RH @ exp_so3(omegaH_body_rl * dt)
        thetaH_cmd = euler_zyx_from_R(RH_cmd)
        thetaH_cmd = self._clamp_head(thetaH_cmd)

        # === Step H（关键）：头更新后眼中心变了 -> 重算期望方向 g_des_cmd ===
        RH_cmd2 = rot_zyx(thetaH_cmd[0], thetaH_cmd[1], thetaH_cmd[2])
        pE_cmd = RH_cmd2 @ self.rHE
        g_des_cmd = normalize(pT_next - pE_cmd)

        # === Step I（修改后的关键）：先积分“命令 gaze 方向” g_cmd，再在新头姿态下反解眼角 ===
        # 设计思想：
        #   - 过去的实现：眼总是直接追 g_des_cmd（几何上正好看向目标），这会让 latency/open-loop 阶段也过早对准目标。
        #   - 现在的实现：维护一个内部命令 gaze 方向 self.g_cmd_prev，
        #     用 Step D 得到的 omegaG_cmd 去积分它，得到本周期的 g_cmd_next。
        #   - 然后在新的头姿态 RH_cmd2 下，让眼去对齐 g_cmd_next，而不是直接对齐 g_des_cmd。
        #   - 这样 latency/open-loop/closed-loop 的差异会真实地体现在 gaze 方向的演化过程中。

        # 第一次进入控制器时，用当前实际 gaze 方向初始化内部命令 gaze 方向
        if self.g_cmd_prev is None:
            self.g_cmd_prev = normalize(g_cur).copy()

        # 用本周期生成的 gaze 角速度命令 omegaG_cmd 积分得到“下一拍的命令 gaze 方向”
        # 注意：
        #   omegaG_cmd 是 {B} 系（空间坐标系）下的 gaze 角速度，
        #   因此对方向向量做更新时，应该左乘 ExpSO3(omegaG_cmd * dt)。
        g_cmd_next = exp_so3(omegaG_cmd * dt) @ self.g_cmd_prev
        g_cmd_next = normalize(g_cmd_next)

        # 在新头姿态下，把命令 gaze 方向变换到头坐标系，再反解成眼yaw/pitch
        g_head_cmd = RH_cmd2.T @ g_cmd_next
        thetaE_geo = vec_to_yaw_pitch(g_head_cmd)

        # 眼角速度命令：对“命令 gaze 对应的几何眼角”做限速/限加速度跟踪
        eyeVel_cmd = (thetaE_geo - thetaE) / dt
        eyeVel_cmd = sat(eyeVel_cmd, self.p.vE_max)
        eyeVel_cmd = rate_limit(eyeVel_cmd, self.eyeVel_prev, self.p.aE_max, dt)
        self.eyeVel_prev = eyeVel_cmd.copy()

        thetaE_cmd = thetaE + eyeVel_cmd * dt
        thetaE_cmd = self._clamp_eye(thetaE_cmd)

        # 更新内部命令 gaze 方向缓存，供下一周期继续积分
        self.g_cmd_prev = g_cmd_next.copy()

        return thetaE_cmd, thetaH_cmd