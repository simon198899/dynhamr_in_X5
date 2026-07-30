"""Online hand optimizer — normalized numerical gradient descent on 6 params.

Optimizes trans(3) + root_orient(3) while holding hand_pose(45) fixed from E2.
Uses fixed-size steps along the gradient direction (not lr * raw_grad) so it's
robust to loss scale variations across scenes.

3 steps x (6 params x 2 fwd) = 36 MANO calls per optimization.
MANO ~16ms/call on X5 -> ~576ms per opt call.
"""
import numpy as np


class OnlineHandOptimizer:
    def __init__(self, mano_model, fx=320., fy=320., cx=160., cy=160.,
                 step_t=0.01, step_r=0.05, steps=3, eps=0.003):
        """
        :param step_t: trans step size in meters (default 1cm)
        :param step_r: root_orient step size in radians (default ~3deg)
        :param steps: number of gradient descent iterations
        :param eps: finite difference epsilon for numerical gradient
        """
        self.mano = mano_model
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.step_t = step_t
        self.step_r = step_r
        self.steps = steps
        self.eps = eps
        self.params = np.zeros(6, dtype=np.float32)
        self.hand_pose = np.zeros(45, dtype=np.float32)  # fixed from E2
        self.last_losses = {}
        self._initialized = False
        self._call_count = 0

    def _forward(self, p, is_right=1):
        """MANO forward at params p=[tx,ty,tz,rx,ry,rz] with fixed E2 hand_pose."""
        import torch
        from dynhamr_shared.utils import run_mano
        trans = p[:3].copy(); root = p[3:6].copy()
        tt = torch.from_numpy(trans.reshape(1,1,3)).float()
        rt = torch.from_numpy(root.reshape(1,1,3)).float()
        pt = torch.from_numpy(self.hand_pose.reshape(1,1,45)).float()
        rtensor = torch.tensor([[float(is_right)]])
        j3d = run_mano(self.mano, tt, rt, pt, rtensor)['joints'][0,0].cpu().numpy()
        z = np.maximum(j3d[:,2:3], 0.01)
        proj = np.hstack([j3d[:,:1]*self.fx/z+self.cx, j3d[:,1:2]*self.fy/z+self.cy])
        return proj, j3d

    def _loss_val(self, proj, kp, conf):
        """Weighted L2 loss scalar."""
        err = proj - kp  # (21,2)
        se = (err**2).sum(axis=-1)  # (21,) squared pixel error per joint
        w = conf**2
        return float((w * se).mean())

    def set_init(self, trans, root, hp):
        self.params[:3] = trans.ravel().astype(np.float32)
        self.params[3:] = root.ravel().astype(np.float32)
        self.hand_pose = hp.ravel().astype(np.float32)
        self._initialized = True

    def update_params(self, trans, root, hp):
        new = np.concatenate([trans.ravel(), root.ravel()]).astype(np.float32)
        self.params = 0.3 * new + 0.7 * self.params
        hp_new = hp.ravel().astype(np.float32)
        self.hand_pose = 0.3 * hp_new + 0.7 * self.hand_pose

    def optimize(self, kp, kp_conf, is_right=1):
        if not self._initialized: return None
        self._call_count += 1
        dbg = (self._call_count <= 0)

        obs = kp.astype(np.float32)
        conf = kp_conf.astype(np.float32)

        # Initial loss
        proj0, _ = self._forward(self.params, is_right)
        l0 = self._loss_val(proj0, obs, conf)
        p0 = np.sqrt(((proj0-obs)**2).sum(axis=-1)).mean()

        p0_init = self.params.copy()
        if dbg:
            print(f"  [opt#{self._call_count}] init: err={p0:.1f}px "
                  f"t={self.params[:3].round(3)} r={self.params[3:].round(3)}",
                  flush=True)

        best_p = self.params.copy()
        best_err = p0

        for step in range(self.steps):
            # Compute numerical gradient for all 6 params
            grad = np.zeros(6, dtype=np.float64)
            for d in range(6):
                pp = self.params.copy(); pp[d] += self.eps
                proj_p, _ = self._forward(pp, is_right)
                lp = self._loss_val(proj_p, obs, conf)

                pm = self.params.copy(); pm[d] -= self.eps
                proj_m, _ = self._forward(pm, is_right)
                lm = self._loss_val(proj_m, obs, conf)

                grad[d] = (lp - lm) / (2.0 * self.eps)

            # Normalized gradient step: fixed step size in gradient direction
            grad_t = grad[:3]
            grad_r = grad[3:]
            norm_t = np.linalg.norm(grad_t)
            norm_r = np.linalg.norm(grad_r)

            delta = np.zeros(6, dtype=np.float64)
            if norm_t > 1e-10:
                delta[:3] = -self.step_t * grad_t / norm_t
            if norm_r > 1e-10:
                delta[3:] = -self.step_r * grad_r / norm_r

            self.params = self.params + delta
            self.params[2] = np.clip(self.params[2], 0.02, 2.0)
            self.params[3:6] = np.clip(self.params[3:6], -3.14, 3.14)

            # Evaluate
            proj_cur, _ = self._forward(self.params, is_right)
            p_cur = np.sqrt(((proj_cur-obs)**2).sum(axis=-1)).mean()
            if p_cur < best_err:
                best_err = p_cur
                best_p = self.params.copy()

            if dbg:
                print(f"  [opt#{self._call_count}] step{step}: err={p_cur:.1f}px "
                      f"g_t=[{grad_t[0]:.0f},{grad_t[1]:.0f},{grad_t[2]:.0f}] "
                      f"g_r=[{grad_r[0]:.0f},{grad_r[1]:.0f},{grad_r[2]:.0f}] "
                      f"d_t=[{delta[0]:.3f},{delta[1]:.3f},{delta[2]:.3f}] "
                      f"d_r=[{delta[3]:.3f},{delta[4]:.3f},{delta[5]:.3f}]",
                      flush=True)

        # Restore best
        self.params = best_p
        proj_f, j3d_f = self._forward(self.params, is_right)
        pxf = np.sqrt(((proj_f-obs)**2).sum(axis=-1)).mean()
        lf = self._loss_val(proj_f, obs, conf)

        if dbg:
            delta_params = best_p - p0_init
            print(f"  [opt#{self._call_count}] final: err={p0:.1f}->{pxf:.1f}px "
                  f"delta_t=[{delta_params[0]:.3f},{delta_params[1]:.3f},{delta_params[2]:.3f}] "
                  f"delta_r=[{delta_params[3]:.3f},{delta_params[4]:.3f},{delta_params[5]:.3f}]",
                  flush=True)

        # Track which direction each parameter moved (for diagnostics)
        reduction_pct = float((1-pxf/max(p0,0.01))*100)

        self.last_losses = {
            'joints2d': lf,
            'smooth': 0,
            'depth': 0,
            'initial_err': float(p0),
            'final_err': float(pxf),
            'reduction_pct': reduction_pct,
        }
        return {
            'trans': self.params[:3].copy(),
            'root_orient': self.params[3:].copy(),
            'hand_pose': self.hand_pose.copy(),
            'joints3d': j3d_f,
            'losses': self.last_losses,
        }
