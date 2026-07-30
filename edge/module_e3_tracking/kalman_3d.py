"""Kalman filter for smooth 3D wrist tracking (6D: position + velocity).

State: [tx, ty, tz, vx, vy, vz] in camera frame
Process: constant velocity model (dt between frames)
Observation: estimated trans from depth estimator
"""
import numpy as np


class WristKalman6D:
    """Constant-velocity Kalman filter for wrist 3D position.

    Usage:
        kf = WristKalman6D(dt=0.033)
        kf.init(trans_init)  # first observation
        for each frame:
            kf.predict()
            kf.update(trans_obs)
            trans_smooth = kf.position()
    """

    def __init__(self, dt=1.0/30, pos_noise=0.001, vel_noise=0.5, obs_noise=0.01):
        self.dt = dt
        self.n = 6
        self.m = 3  # observe position only

        # State transition: constant velocity
        self.F = np.eye(6, dtype=np.float32)
        self.F[0, 3] = dt
        self.F[1, 4] = dt
        self.F[2, 5] = dt

        # Observation: position only
        self.H = np.zeros((3, 6), dtype=np.float32)
        self.H[0, 0] = 1
        self.H[1, 1] = 1
        self.H[2, 2] = 1

        # Process noise (position + velocity)
        q_pos = pos_noise * dt * dt
        q_vel = vel_noise * dt
        self.Q = np.eye(6, dtype=np.float32)
        self.Q[0:3, 0:3] = q_pos
        self.Q[3:6, 3:6] = q_vel

        # Observation noise (3D position uncertainty)
        self.R = np.eye(3, dtype=np.float32) * obs_noise

        # Initial uncertainty
        self.P = np.eye(6, dtype=np.float32) * 1.0

        self.x = np.zeros(6, dtype=np.float32)  # state
        self._initialized = False

    def init(self, pos):
        """Initialize state with first position observation."""
        self.x[0:3] = pos
        self.x[3:6] = 0.0
        self.P = np.eye(6, dtype=np.float32) * 0.1
        self._initialized = True

    def predict(self, dt=None):
        """Predict state forward by dt seconds. Uses stored dt if None."""
        if dt is not None:
            self.F[0, 3] = dt
            self.F[1, 4] = dt
            self.F[2, 5] = dt
        if not self._initialized:
            return
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, obs, confidence=1.0):
        """Kalman update with 3D position observation.
        :param obs: (3,) observed position
        :param confidence: [0,1] weight — lower = trust less
        """
        if not self._initialized:
            self.init(obs)
            return

        # Scale observation noise by inverse confidence
        alpha = max(0.01, confidence)
        R_scaled = self.R / alpha

        # Innovation
        z_hat = self.H @ self.x
        y = obs - z_hat
        S = self.H @ self.P @ self.H.T + R_scaled

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Update
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P

    def position(self):
        """Get filtered 3D position."""
        return self.x[0:3].copy()

    def velocity(self):
        """Get filtered 3D velocity."""
        return self.x[3:6].copy()
