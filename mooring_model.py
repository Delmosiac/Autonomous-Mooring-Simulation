# mooring_model.py
import numpy as np
from scipy.integrate import solve_ivp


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


class MooringSimulator:
    def __init__(self, params):
        """
        params: 包含所有仿真参数的字典
        """
        self.__dict__.update(params)  # 将所有参数设为属性

    def ship_motion(self, t):
        return self.ship_amp * np.sin(2 * np.pi * self.ship_freq * t)

    def system_dynamics(self, t, state, pid):
        x, v, P = state
        x_ship = self.ship_motion(t)
        x_rel = x - x_ship

        # 压力控制
        pressure_error = (self.P_atm - self.target_vacuum_ratio * self.P_atm) - P
        S_pump = pid.update(pressure_error)
        S_pump = np.clip(S_pump, 0, self.pump_flow_rate)

        # 吸附力
        if x_rel < 0.01:
            Q_leak = self.leak_coeff * (self.P_atm - P)
            V_chamber = self.A_pad * 0.01
            dP_dt = (Q_leak - S_pump) * self.P_atm / V_chamber
            F_suction = (self.P_atm - P) * self.A_pad
        else:
            dP_dt = 0.0
            F_suction = 0.0

        # 受力
        F_damping = -self.b * v
        F_spring = -self.k * (x - x_ship)
        F_control = self.kp_pos * (x_ship - x) + self.kd_pos * (0 - v)

        a = (F_damping + F_spring + F_suction + F_control) / self.m
        return [v, a, dP_dt]

    def run(self, t_end=20, dt=0.01):
        t_eval = np.arange(0, t_end, dt)
        initial_state = [0.0, 0.0, self.P_atm]
        pid = PIDController(self.kp_pressure, self.ki_pressure, 0.0, dt)

        sol = solve_ivp(
            lambda t, y: self.system_dynamics(t, y, pid),
            (0, t_end), initial_state, t_eval=t_eval, method='RK45'
        )
        return sol