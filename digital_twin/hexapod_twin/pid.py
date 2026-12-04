"""PID controller, identical to ``struct PID`` in HexapodMain.ino.

    integ = constrain(integ + ki*err*dt, -iLim, iLim)      # anti-windup clamp
    deriv = first ? 0 : -(meas - prevMeas)/dt              # derivative on measurement
    out   = constrain(kp*err + integ + kd*deriv, -outLim, outLim)
"""
from __future__ import annotations


class PID:
    def __init__(self, kp: float, ki: float, kd: float, out_lim: float, i_lim: float):
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.out_lim, self.i_lim = float(out_lim), float(i_lim)
        self.integ = 0.0
        self.prev_meas = 0.0
        self.first = True
        # last terms (telemetry only, not in the firmware)
        self.p_term = self.i_term = self.d_term = 0.0

    def reset(self) -> None:
        """Firmware reset(): clears the integral and the derivative history
        (prevMeas is kept, exactly like the firmware)."""
        self.integ = 0.0
        self.first = True

    def set_gains(self, kp=None, ki=None, kd=None, i_lim=None, out_lim=None) -> None:
        if kp is not None:
            self.kp = float(kp)
        if ki is not None:
            self.ki = float(ki)
        if kd is not None:
            self.kd = float(kd)
        if i_lim is not None:
            self.i_lim = float(i_lim)
        if out_lim is not None:
            self.out_lim = float(out_lim)

    def update(self, err: float, meas: float, dt: float) -> float:
        """err = setpoint - measurement."""
        self.integ = _constrain(self.integ + self.ki * err * dt, -self.i_lim, self.i_lim)
        deriv = 0.0 if self.first else -(meas - self.prev_meas) / dt
        self.first = False
        self.prev_meas = meas
        self.p_term, self.i_term, self.d_term = self.kp * err, self.integ, self.kd * deriv
        return _constrain(self.p_term + self.integ + self.d_term, -self.out_lim, self.out_lim)


def _constrain(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v
