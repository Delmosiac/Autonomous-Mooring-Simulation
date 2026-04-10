import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

st.set_page_config(page_title="真空自动系泊仿真器", layout="wide")
st.title("🚢 真空式自动系泊系统仿真器")
# ==================== 侧边栏：参数调节 ====================
st.sidebar.header("系统参数调节")

# 物理参数
m = st.sidebar.slider("吸盘+机械臂质量 (kg)", 1.0, 50.0, 10.0, 1.0)
b = st.sidebar.slider("阻尼系数 (N·s/m)", 0.0, 20.0, 5.0, 0.5)
k = st.sidebar.slider("结构刚度 (N/m)", 10.0, 500.0, 100.0, 10.0)
A_pad = st.sidebar.slider("吸盘面积 (m²)", 0.01, 0.5, 0.1, 0.01)
leak_coeff = st.sidebar.slider("泄漏系数 (×10⁻⁵)", 0.1, 10.0, 1.0, 0.1) * 1e-5

# 控制参数
kp_pos = st.sidebar.slider("位置控制 P 增益", 100, 20000, 5000, 100)
kd_pos = st.sidebar.slider("位置控制 D 增益", 0, 500, 100, 10)
kp_pressure = st.sidebar.slider("压力控制 P 增益 (×10⁻⁵)", 0.1, 10.0, 1.0, 0.1) * 1e-5
ki_pressure = st.sidebar.slider("压力控制 I 增益 (×10⁻⁷)", 0.0, 10.0, 1.0, 0.1) * 1e-7

# 扰动参数
ship_amp = st.sidebar.slider("船舶晃动幅度 (m)", 0.0, 0.5, 0.1, 0.02)
ship_freq = st.sidebar.slider("船舶晃动频率 (Hz)", 0.05, 0.5, 0.2, 0.05)

# 仿真时长
t_end = st.sidebar.slider("仿真时长 (s)", 5, 60, 20, 5)

# 常量
P_atm = 101325
target_vacuum_ratio = 0.8
pump_flow_rate = 0.05

# ==================== PID控制器类（保持不变）====================
class PIDController:
    def __init__(self, Kp, Ki, Kd, dt):
        self.Kp, self.Ki, self.Kd = Kp, Ki, Kd
        self.dt = dt
        self.integral = 0.0
        self.prev_error = 0.0

    def update(self, error):
        self.integral += error * self.dt
        derivative = (error - self.prev_error) / self.dt if self.dt > 0 else 0
        self.prev_error = error
        return self.Kp * error + self.Ki * self.integral + self.Kd * derivative

# ==================== 系统动力学（复用你的代码）====================
def ship_motion(t):
    return ship_amp * np.sin(2 * np.pi * ship_freq * t)


def system_dynamics(t, state, pid, ship_pos_func):
    x, v, P = state
    x_ship = ship_pos_func(t)
    x_rel = x - x_ship

    # 压力控制
    pressure_error = (P_atm - target_vacuum_ratio * P_atm) - P
    S_pump = pid.update(pressure_error)
    S_pump = np.clip(S_pump, 0, pump_flow_rate)

    # 吸附力
    if x_rel < 0.01:
        Q_leak = leak_coeff * (P_atm - P)
        V_chamber = A_pad * 0.01
        dP_dt = (Q_leak - S_pump) * P_atm / V_chamber
        F_suction = (P_atm - P) * A_pad
    else:
        dP_dt = 0.0
        F_suction = 0.0

    # 受力
    F_damping = -b * v
    F_spring = -k * (x - x_ship)

    # ========== 确认有这两行 ==========
    F_control = kp_pos * (x_ship - x) + kd_pos * (0 - v)
    a = (F_damping + F_spring + F_suction + F_control) / m
    # =================================

    return [v, a, dP_dt]

# ==================== 运行仿真按钮 ====================
if st.sidebar.button("▶ 运行仿真", type="primary"):
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
    plt.rcParams['axes.unicode_minus'] = False
    dt = 0.01
    t_eval = np.arange(0, t_end, dt)
    initial_state = [0.0, 0.0, P_atm]
    pid = PIDController(kp_pressure, ki_pressure, 0.0, dt)

    with st.spinner("仿真计算中..."):
        sol = solve_ivp(
            system_dynamics, (0, t_end), initial_state, t_eval=t_eval,
            args=(pid, ship_motion), method='RK45'
        )

    # 绘图
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    t = sol.t
    x = sol.y[0]
    P = sol.y[2]

    x_ship_vals = [ship_motion(ti) for ti in t]
    F_suction_vals = [(P_atm - Pi) * A_pad if (xi - ship_motion(ti)) < 0.01 else 0
                      for xi, Pi, ti in zip(x, P, t)]

    axes[0].plot(t, x, 'b-', linewidth=2, label='机械臂')
    axes[0].plot(t, x_ship_vals, 'r--', linewidth=2, label='船舶扰动')
    axes[0].set_ylabel('位置 (m)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, P, 'g-', linewidth=2)
    axes[1].axhline(P_atm - target_vacuum_ratio * P_atm, color='r', linestyle='--', label='目标压力')
    axes[1].set_ylabel('压力 (Pa)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, F_suction_vals, 'm-', linewidth=2)
    axes[2].set_xlabel('时间 (s)')
    axes[2].set_ylabel('吸附力 (N)')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    st.success(f"仿真完成！最终吸附力: {F_suction_vals[-1]:.1f} N")