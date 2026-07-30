"""E3 Pipeline v2: online 3D hand tracking with Dyn-HaMR optimization.

Per-MP-update (5Hz): trans + root_orient + hand_pose refined via 3-5 Adam steps
  minimizing joints2d reproj + temporal smooth + pose_prior + depth constraint.

Between MP: Kalman filter for trans, cached MANO shifted for joints display.
"""
import sys, os, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .depth_estimator import (
    estimate_hand_bbox_2d, depth_from_bbox, estimate_trans,
    estimate_root_orient_from_palm, estimate_hand_pose_from_world,
)
from .kalman_3d import WristKalman6D
from .online_optimizer import OnlineHandOptimizer


class Hand3DState:
    __slots__ = ('trans', 'root_orient', 'hand_pose', 'betas',
                 'joints3d', 'vertices', 'is_right', 'kf',
                 '_cached_joints3d', '_cached_verts', '_cached_trans',
                 '_need_optimize', 'optimizer')
    def __init__(self, is_right=1):
        self.trans = np.zeros(3, dtype=np.float32)
        self.root_orient = np.zeros(3, dtype=np.float32)
        self.hand_pose = np.zeros(45, dtype=np.float32)
        self.betas = np.zeros(10, dtype=np.float32)
        self.joints3d = np.zeros((21, 3), dtype=np.float32)
        self.vertices = np.zeros((778, 3), dtype=np.float32)
        self.is_right = is_right
        self.kf = WristKalman6D()
        self._cached_trans = np.zeros(3, dtype=np.float32)
        self._cached_joints3d = np.zeros((21, 3), dtype=np.float32)
        self._cached_verts = np.zeros((778, 3), dtype=np.float32)
        self._need_optimize = True
        self.optimizer = None  # OnlineHandOptimizer


class E3Pipeline:
    """Online 3D hand tracker with Dyn-HaMR losses."""

    def __init__(self, model_dir="/app/dynhamr/models",
                 fx=320., fy=320., cx=160., cy=160.,
                 real_hand_w=0.10, kalman_dt=1./60,
                 opt_lr=0.005, opt_steps=5):
        self.fx, self.fy = fx, fy
        self.cx, self.cy = cx, cy
        self.real_hand_w = real_hand_w
        self.kalman_dt = kalman_dt
        self.opt_lr = opt_lr
        self.opt_steps = opt_steps
        self.model_dir = model_dir

        self._hands = {}
        self._mano = None
        self._fc = 0

    def open(self):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from dynhamr_shared import MANO
        self._mano = MANO(
            model_path=self.model_dir, is_rhand=True,
            num_pca_comps=45, flat_hand_mean=False,
            batch_size=1, pose2rot=True,
        )
        return self

    def close(self):
        self._mano = None; self._hands.clear()

    def process(self, e1_output):
        result = e1_output.hand_results
        n_hands = result.keypoints.shape[0]
        self._fc += 1
        hands_out = []

        for h in range(n_hands):
            kp = result.keypoints[h]
            kp_conf = result.keypoints_conf[h] if hasattr(result, 'keypoints_conf') else np.ones(21, dtype=np.float32) * 0.8
            wl = result.world_landmarks[h] if result.world_landmarks is not None else None

            is_right = 1
            if result.handedness and h < len(result.handedness):
                is_right = 1 if result.handedness[h] == 'Right' else 0

            # Get or create state
            if h not in self._hands:
                st = Hand3DState(is_right=is_right)
                st.optimizer = OnlineHandOptimizer(
                    self._mano, self.fx, self.fy, self.cx, self.cy,
                    lr=self.opt_lr, steps=self.opt_steps)
                self._hands[h] = st
            state = self._hands[h]
            state.is_right = is_right

            # Step 1: depth + trans estimate from 2D bbox
            bbox = estimate_hand_bbox_2d(kp)
            depth = depth_from_bbox(bbox, self.fx, self.real_hand_w)
            trans_obs = estimate_trans(kp[0], depth, self.fx, self.fy, self.cx, self.cy)

            # Step 2: Kalman predict + update
            dt = self.kalman_dt if self._fc > 1 else 0.033
            state.kf.predict(dt)
            conf = float(kp_conf.mean())
            state.kf.update(trans_obs, confidence=conf)
            state.trans = state.kf.position()

            # Step 3: root_orient from palm
            if wl is not None:
                ro = estimate_root_orient_from_palm(wl)
                if ro is not None:
                    alpha = 0.3
                    state.root_orient = alpha * ro + (1 - alpha) * state.root_orient

            # Step 4: hand_pose init from world landmarks
            if wl is not None:
                hp = estimate_hand_pose_from_world(wl)
                state.hand_pose = hp

            # Step 5: Optimization (when MP delivers fresh keypoints with wl)
            opt_losses = {}
            if wl is not None and state.optimizer is not None:
                opt = state.optimizer
                if not opt._initialized:
                    opt.set_init(state.trans, state.root_orient, state.hand_pose)
                else:
                    opt.update_params(state.trans, state.root_orient, state.hand_pose)

                opt_result = opt.optimize(kp, kp_conf, is_right)
                if opt_result is not None:
                    state.trans = opt_result['trans']
                    state.root_orient = opt_result['root_orient']
                    state.hand_pose = opt_result['hand_pose']
                    opt_losses = opt_result.get('losses', {})
                    state._need_optimize = False

            # Step 6: MANO forward ONLY when MP delivers fresh data (wl != None)
            if wl is not None:
                self._run_mano(state)

            # Step 7: Shifted joints from cache for display between optimizations
            t_delta = state.trans - state._cached_trans
            state.joints3d = state._cached_joints3d + t_delta.reshape(1, 3)
            state.vertices = state._cached_verts + t_delta.reshape(1, 3)

            hands_out.append({
                'id': h, 'is_right': is_right,
                'trans': state.trans.copy(),
                'root_orient': state.root_orient.copy(),
                'hand_pose': state.hand_pose.copy(),
                'betas': state.betas.copy(),
                'joints3d': state.joints3d.copy(),
                'vertices': state.vertices.copy(),
                'depth': depth, 'bbox': bbox,
                'opt_losses': opt_losses,
            })

        return {'frame_id': e1_output.frame_id,
                'timestamp': e1_output.timestamp,
                'hands': hands_out}

    def _run_mano(self, state):
        try:
            trans_t = torch.from_numpy(state.trans.reshape(1,1,3)).float()
            root_t  = torch.from_numpy(state.root_orient.reshape(1,1,3)).float()
            pose_t  = torch.from_numpy(state.hand_pose.reshape(1,1,45)).float()
            right_t = torch.tensor([[state.is_right]], dtype=torch.float32)

            from dynhamr_shared.utils import run_mano
            out = run_mano(self._mano, trans_t, root_t, pose_t, right_t)

            state._cached_joints3d = out['joints'][0,0].detach().cpu().numpy()
            state._cached_verts    = out['vertices'][0,0].detach().cpu().numpy()
            state._cached_trans    = state.trans.copy()
            state.joints3d = state._cached_joints3d.copy()
            state.vertices  = state._cached_verts.copy()
        except Exception as e:
            pass
