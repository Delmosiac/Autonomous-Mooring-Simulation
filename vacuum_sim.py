# 1. 【关键修复】使用 Agg 后端，不弹窗，直接保存图片
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import numpy as np
from scipy.integrate import solve_ivp
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']  # 优先使用黑体、微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号 '-' 显示为方块的问题
print("===== 程序开始运行 (静默绘图模式) =====")

# ==================== 第1部分：系统参数定义 ====================
m = 10.0
b = 5.0
k = 100.0
A_pad = 0.1
P_atm = 101325
target_vacuum_ratio = 0.8
leak_coeff = 1e-5
pump_flow_rate = 0.05
ship_amp = 0.1
ship_freq = 0.2

# ==================== 第2部分：PID控制器类 ====================
class PIDController:
    def __init__(self, Kp, Ki, Kd, dt):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.integral = 0
        self.prev_error = 0

    def update(self, error):
        self.integral += error * self.dt
        derivative = (error - self.prev_error) / self.dt
        self.prev_error = error
        return self.Kp * error + self.Ki * self.integral + self.Kd * derivative

# ==================== 第3部分：系统动力学方程 ====================
def system_dynamics(t, state, pid, ship_pos_func):
    x, v, P = state
    x_ship = ship_pos_func(t)
    x_rel = x - x_ship

    # 1. 真空压力控制环（保持不变）
    pressure_error = (P_atm - target_vacuum_ratio * P_atm) - P
    S_pump = pid.update(pressure_error)
    S_pump = np.clip(S_pump, 0, pump_flow_rate)

    # 2. 吸附力计算（保持不变）
    if x_rel < 0.01:
        Q_leak = leak_coeff * (P_atm - P)
        V_chamber = A_pad * 0.01
        dP_dt = (Q_leak - S_pump) * P_atm / V_chamber
        F_suction = (P_atm - P) * A_pad
    else:
        dP_dt = 0
        F_suction = 0

    # 3. 基础受力（保持不变）
    F_damping = -b * v
    F_spring = -k * (x - x_ship)

    # ========== 【新增】4. 机械臂主动位置控制力 ==========
    # 这是让机械臂能主动跟上船舶的关键
    kp_pos = 5000  # 位置误差增益，越大跟踪越快，过大可能震荡
    kd_pos = 100  # 速度阻尼增益，用于抑制震荡

    # 控制力 = 比例项（拉近位置差）+ 微分项（抑制速度）
    F_control = kp_pos * (x_ship - x) + kd_pos * (0 - v)
    # =================================================

    # 5. 计算总加速度（修改了这一行）
    a = (F_damping + F_spring + F_suction + F_control) / m

    return [v, a, dP_dt]

# ==================== 第4部分：船舶运动函数 ====================
def ship_motion(t):
    return ship_amp * np.sin(2 * np.pi * ship_freq * t)

# ==================== 第5部分：仿真设置与运行 ====================
def run_simulation():
    t_start = 0
    t_end = 20
    dt = 0.01
    t_eval = np.arange(t_start, t_end, dt)
    initial_state = [0.0, 0.0, P_atm]
    pid = PIDController(Kp=1e-5, Ki=1e-7, Kd=0, dt=dt)

    print("仿真运行中...")
    solution = solve_ivp(
        system_dynamics,
        (t_start, t_end),
        initial_state,
        t_eval=t_eval,
        args=(pid, ship_motion),
        method='RK45'
    )
    print(f"仿真完成！共计算 {len(solution.t)} 个数据点。")
    return solution

# ==================== 第6部分：结果可视化 (静默保存) ====================
def plot_results(solution):
    t = solution.t
    x = solution.y[0]
    v = solution.y[1]
    P = solution.y[2]

    x_ship = [ship_motion(ti) for ti in t]
    F_suction = []
    for xi, Pi, ti in zip(x, P, t):
        if (xi - ship_motion(ti)) < 0.01:
            F = (P_atm - Pi) * A_pad
        else:
            F = 0
        F_suction.append(F)

    # 创建图形并绘制
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle('真空自动系泊系统仿真结果', fontsize=14)

    axes[0].plot(t, x, 'b-', linewidth=2, label='机械臂位置')
    axes[0].plot(t, x_ship, 'r--', linewidth=2, label='船舶位置（扰动）')
    axes[0].set_ylabel('位置 (m)')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, P, 'g-', linewidth=2)
    target_P = P_atm - target_vacuum_ratio * P_atm
    axes[1].axhline(y=target_P, color='r', linestyle='--', linewidth=1.5, label='目标压力')
    axes[1].set_ylabel('腔内压力 (Pa)')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, F_suction, 'm-', linewidth=2)
    axes[2].set_xlabel('时间 (s)')
    axes[2].set_ylabel('吸附力 (N)')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()

    # 2. 【关键修改】只保存图片，不弹出窗口
    filename = 'mooring_sim_result.png'
    plt.savefig(filename, dpi=150)
    print(f"✅ 图表已成功保存为文件: {filename}")
    print("   请在你的项目文件夹中找到它并双击打开。")
    plt.close(fig) # 关闭图形，释放内存

# ==================== 第7部分：主程序入口 ====================
if __name__ == "__main__":
    sol = run_simulation()
    plot_results(sol)

    print("\n===== 仿真结果摘要 =====")
    print(f"最终机械臂位置: {sol.y[0, -1]:.3f} m")
    print(f"最终真空腔压力: {sol.y[2, -1]:.1f} Pa")
    print(f"压力达到目标值(-80%大气压): {sol.y[2, -1] < P_atm * 0.3}")
    print("\n===== 程序运行结束 =====")