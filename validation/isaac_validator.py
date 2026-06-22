from isaacgym import gymapi, gymtorch
import os, sys, time
import numpy as np
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)
from utils.controller import controller


class IsaacValidator:
    def __init__(self, robot_name, joint_orders, batch_size, gpu=0,
                 is_filter=False, use_gui=False, robot_friction=3.2,
                 object_friction=3.2, steps_per_sec=100, grasp_step=100,
                 debug_interval=0.01):
        self.gym            = gymapi.acquire_gym()
        self.robot_name     = robot_name
        self.joint_orders   = joint_orders
        self.batch_size     = batch_size
        self.gpu            = gpu
        self.is_filter      = is_filter
        self.robot_friction  = robot_friction
        self.object_friction = object_friction
        self.steps_per_sec  = steps_per_sec
        self.grasp_step     = grasp_step
        self.debug_interval = debug_interval
        self._stiffness = 80.0
        self._damping   = 5.0
        self._armature  = 0.001
        self._effort    = 10.0   # increased for WujiHand finger strength
        self._inner_target = None

        sp = gymapi.SimParams()
        sp.dt       = 1 / steps_per_sec
        sp.substeps = 8
        sp.gravity  = gymapi.Vec3(0.0, 0.0, 0.0)
        sp.physx.use_gpu                    = True
        sp.physx.solver_type                = 1
        sp.physx.num_position_iterations    = 12
        sp.physx.num_velocity_iterations    = 1
        sp.physx.contact_offset             = 0.001
        sp.physx.rest_offset                = 0.0
        sp.physx.max_depenetration_velocity = 0.005
        self.sim_params = sp
        self.sim = self.gym.create_sim(gpu, gpu, gymapi.SIM_PHYSX, sp)

        self.viewer = None
        if use_gui:
            cp = gymapi.CameraProperties()
            cp.width, cp.height = 1920, 1080
            cp.use_collision_geometry = True
            self.viewer = self.gym.create_viewer(self.sim, cp)
            self.gym.viewer_camera_look_at(
                self.viewer, None, gymapi.Vec3(1,0,0), gymapi.Vec3(0,0,0))

        self.envs, self.robot_handles, self.object_handles = [], [], []
        self.rigid_body_num = self.contact_forces = None
        self.tip_indices    = []
        self.front_indices  = []
        self.urdf2isaac = self.isaac2urdf = self.object_force = None

    def set_asset(self, robot_path, robot_file, object_path, object_file):
        r = gymapi.AssetOptions()
        r.fix_base_link = r.collapse_fixed_joints = r.disable_gravity = True
        r.thickness = 0.001
        for a in ["enable_self_collisions", "self_collisions"]:
            if hasattr(r, a): setattr(r, a, False)
        o = gymapi.AssetOptions()
        o.override_com = o.override_inertia = True
        o.density = 1500
        self.robot_asset  = self.gym.load_asset(self.sim, robot_path, robot_file, r)
        self.object_asset = self.gym.load_asset(self.sim, object_path, object_file, o)
        self.rigid_body_num = (
            self.gym.get_asset_rigid_body_count(self.robot_asset) +
            self.gym.get_asset_rigid_body_count(self.object_asset))

    def create_envs(self):
        for i in range(self.batch_size):
            env = self.gym.create_env(self.sim,
                gymapi.Vec3(-1,-1,-1), gymapi.Vec3(1,1,1),
                int(self.batch_size**0.5))
            self.envs.append(env)
            oh = self.gym.create_actor(env, self.object_asset,
                gymapi.Transform(), "obj_%d" % i, i, 0)
            rh = self.gym.create_actor(env, self.robot_asset,
                gymapi.Transform(), "rob_%d" % i, i, 1)
            self.object_handles.append(oh)
            self.robot_handles.append(rh)
            for h, f in [(oh, self.object_friction), (rh, self.robot_friction)]:
                sp = self.gym.get_actor_rigid_shape_properties(env, h)
                for s in sp: s.friction = f
                self.gym.set_actor_rigid_shape_properties(env, h, sp)
            p = self.gym.get_actor_dof_properties(env, rh)
            p["driveMode"].fill(gymapi.DOF_MODE_POS)
            p["stiffness"].fill(self._stiffness)
            p["damping"].fill(self._damping)
            p["armature"].fill(self._armature)
            p["effort"].fill(self._effort)
            # stronger drive on the 6 virtual wrist DOF: default effort/stiffness
            # cannot move the whole hand mass over multi-cm retraction within Phase0
            if os.environ.get("WRIST_STRONG_DRIVE", "1") == "1":
                for n in self.joint_orders[:6]:
                    bi = self.gym.find_actor_dof_index(env, rh, n, gymapi.DOMAIN_ACTOR)
                    if i == 0:
                        print("[Drive] base joint %s -> isaac dof %d" % (n, bi))
                    p["stiffness"][bi] = 400.0
                    p["damping"][bi] = 20.0
                    p["effort"][bi] = 200.0
            self.gym.set_actor_dof_properties(env, rh, p)

        op = self.gym.get_actor_rigid_body_properties(
            self.envs[0], self.object_handles[0])
        self.object_force = 0.5 * torch.tensor([x.mass for x in op])
        self.gym.prepare_sim(self.sim)
        self.contact_forces = gymtorch.wrap_tensor(
            self.gym.acquire_net_contact_force_tensor(self.sim))
        rd = self.gym.get_actor_rigid_body_dict(self.envs[0], self.robot_handles[0])

        self.tip_indices = [
            v for k, v in rd.items()
            if any(x in k.lower() for x in ["distal", "tip", "link3", "link2", "middle"])
            and not any(y in k.lower() for y in ["palm", "base", "root", "link1"])]
        print("[Tactile] tip_indices: %s (total %d)" % (
            self.tip_indices, len(self.tip_indices)))

        PALM_KEYWORDS = ["palm", "base", "root", "forearm", "wrist",
                         "virtual", "world", "mount"]
        self.front_indices = [
            v for k, v in rd.items()
            if not any(y in k.lower() for y in PALM_KEYWORDS)]
        print("[Tactile] front_indices (trigger zone): %s (total %d)" % (
            self.front_indices, len(self.front_indices)))

        self.urdf2isaac = np.array([
            self.gym.find_actor_dof_index(
                self.envs[0], self.robot_handles[0], n, gymapi.DOMAIN_ACTOR)
            for n in self.joint_orders])
        self.isaac2urdf = np.argsort(self.urdf2isaac)

    def set_actor_pose_dof(self, q):
        outer, inner = controller(self.robot_name, q)
        self._inner_target = inner
        for i in range(len(self.envs)):
            st = self.gym.get_actor_dof_states(
                self.envs[i], self.robot_handles[i], gymapi.STATE_ALL).copy()
            st["pos"] = outer[i, self.urdf2isaac].numpy()
            st["vel"][:] = 0
            self.gym.set_actor_dof_states(
                self.envs[i], self.robot_handles[i], st, gymapi.STATE_ALL)
            self.gym.set_actor_dof_position_targets(
                self.envs[i], self.robot_handles[i],
                inner[i, self.urdf2isaac].numpy())

    def set_actor_pose_dof_split(self, outer_q, inner_q, approach_q=None):
        # approach_q: optional Phase0 target (e.g. original wrist + open fingers),
        # so the hand approaches first and only closes fingers in Phase1
        self._inner_target = inner_q
        phase0_target = approach_q if approach_q is not None else inner_q
        self._outer_q = outer_q
        self._phase0_target = phase0_target
        for i in range(len(self.envs)):
            st = self.gym.get_actor_dof_states(
                self.envs[i], self.robot_handles[i], gymapi.STATE_ALL).copy()
            st["pos"] = outer_q[i, self.urdf2isaac].numpy()
            st["vel"][:] = 0
            self.gym.set_actor_dof_states(
                self.envs[i], self.robot_handles[i], st, gymapi.STATE_ALL)
            self.gym.set_actor_dof_position_targets(
                self.envs[i], self.robot_handles[i],
                phase0_target[i, self.urdf2isaac].numpy())

    def _set_dof_targets_only(self, q):
        _, inner = controller(self.robot_name, q)
        self._inner_target = inner
        for i in range(len(self.envs)):
            self.gym.set_actor_dof_position_targets(
                self.envs[i], self.robot_handles[i],
                inner[i, self.urdf2isaac].numpy())

    def _restore_inner_target(self):
        if self._inner_target is not None:
            for i, env in enumerate(self.envs):
                self.gym.set_actor_dof_position_targets(
                    env, self.robot_handles[i],
                    self._inner_target[i, self.urdf2isaac].numpy())

    def run_sim(self, enable_trigger=True, target_q=None):
        APPROACH_STEPS  = 100  # paper: 1 second at 100Hz
        STABLE_FORCE_MIN = 0.5
        STABLE_FORCE_MAX = 100.0

        if target_q is not None:
            self._set_dof_targets_only(target_q)

        print("[Phase0] Approaching (max %d steps)..." % APPROACH_STEPS)
        first_contact_step = -1

        # optional ramped approach (off by default: measured worse than direct
        # PD approach — slow contact lets the free-floating object drift away)
        RAMP_STEPS = int(os.environ.get("PHASE0_RAMP_STEPS", "0"))
        use_ramp = RAMP_STEPS > 0 and getattr(self, "_outer_q", None) is not None

        for step in range(APPROACH_STEPS):
            if use_ramp and step <= RAMP_STEPS:
                alpha = min(1.0, step / float(RAMP_STEPS))
                tgt = (1 - alpha) * self._outer_q + alpha * self._phase0_target
                for i, env in enumerate(self.envs):
                    self.gym.set_actor_dof_position_targets(
                        env, self.robot_handles[i],
                        tgt[i, self.urdf2isaac].numpy())

            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_net_contact_force_tensor(self.sim)
            af = self.contact_forces.view(self.batch_size, self.rigid_body_num, 3)
            max_f = af.norm(dim=-1).max().item()

            if step % 10 == 0:
                print("[Phase0] Step %d | Max Force: %.2fN" % (step, max_f))

            if max_f > STABLE_FORCE_MIN and first_contact_step < 0:
                first_contact_step = step
                print("[Phase0] First contact @ Step %d (%.2fN)" % (step, max_f))

            if (first_contact_step >= 0 and step >= first_contact_step + 10
                    and (not use_ramp or step >= RAMP_STEPS)):
                if STABLE_FORCE_MIN < max_f < STABLE_FORCE_MAX:
                    print("[Phase0] Stable @ Step %d, Force=%.2fN. Entering Phase1." % (
                        step, max_f))
                    break
        else:
            print("[Phase0] Done %d steps." % APPROACH_STEPS)

        self._restore_inner_target()

        # debug: how far is the wrist from its Phase0 target?
        self.gym.refresh_dof_state_tensor(self.sim)
        dof_now = gymtorch.wrap_tensor(
            self.gym.acquire_dof_state_tensor(self.sim)
        ).view(self.batch_size, -1, 2)[..., 0]
        dof_urdf = dof_now[:, self.isaac2urdf].cpu()
        wrist_err = (dof_urdf[:, :3] - self._inner_target[:, :3]).norm(dim=-1)
        print("[Phase0 Debug] wrist dist to target (cm): " + " ".join(
            "%.1f" % (wrist_err[i].item() * 100) for i in range(min(8, self.batch_size))))

        # Phase 1
        TRIGGER_LOW  = 1.0
        TRIGGER_HIGH = 500.0

        for step in range(self.grasp_step):
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_net_contact_force_tensor(self.sim)
            self.gym.refresh_rigid_body_state_tensor(self.sim)
            af = self.contact_forces.view(self.batch_size, self.rigid_body_num, 3)
            f0 = af[0].norm(dim=-1).max().item()
            if step % 10 == 0:
                print("Step %3d | Env 0 Max Force: %.2fN" % (step, f0))

            if enable_trigger:
                best_fi = None
                best_fv = 0.0
                for ti in self.front_indices:
                    fv = self.contact_forces[0 * self.rigid_body_num + ti].norm().item()
                    if fv > best_fv:
                        best_fv = fv
                        best_fi = ti

                if best_fi is not None and TRIGGER_LOW < best_fv < TRIGGER_HIGH:
                    print("\n[Tactile Triggered] Force=%.2fN Step=%d idx=%d" % (
                        best_fv, step, best_fi))
                    rb = self.gym.get_actor_rigid_body_states(
                        self.envs[0], self.robot_handles[0], gymapi.STATE_POS)
                    p = rb["pose"]["p"][best_fi]
                    return "TRIGGERED", {
                        "tip_pos": {"x": float(p["x"]),
                                    "y": float(p["y"]),
                                    "z": float(p["z"])},
                        "step": step}

                if f0 > TRIGGER_HIGH:
                    print("\n[Warning] severe penetration (%.2fN), fail" % f0)
                    fail_success = torch.zeros(self.batch_size, dtype=torch.bool)
                    self.gym.refresh_dof_state_tensor(self.sim)
                    dof = gymtorch.wrap_tensor(
                        self.gym.acquire_dof_state_tensor(self.sim)
                    ).view(self.batch_size, -1, 2)[..., 0]
                    return fail_success, dof[:, self.isaac2urdf].cpu()

            if self.viewer is not None:
                if self.gym.query_viewer_has_closed(self.viewer): break
                t = time.time()
                while time.time() - t < self.debug_interval:
                    self.gym.step_graphics(self.sim)
                    self.gym.draw_viewer(self.viewer, self.sim, True)

        # Phase1 contact check
        self.gym.refresh_net_contact_force_tensor(self.sim)
        af_end = self.contact_forces.view(self.batch_size, self.rigid_body_num, 3)
        phase1_end_force = af_end.norm(dim=-1).max(dim=-1).values.cpu()
        print("[Phase1 Contact] " + " | ".join(
            "Env%d=%.1fN" % (i, phase1_end_force[i].item())
            for i in range(self.batch_size)))
        grasp_contact_mask = phase1_end_force > 0.5
        no_grasp = (~grasp_contact_mask).sum().item()
        if no_grasp > 0:
            print("[Phase1 Contact] WARN: %d envs have NO contact" % no_grasp)
        print("[Phase1 Contact] grasped: %d/%d" % (
            grasp_contact_mask.sum().item(), self.batch_size))

        self.gym.refresh_rigid_body_state_tensor(self.sim)
        _rb    = self.gym.acquire_rigid_body_state_tensor(self.sim)
        rb_gpu = gymtorch.wrap_tensor(_rb)
        start_pos = rb_gpu[::self.rigid_body_num, :3].clone()
        print("[Phase1 Done] base pos recorded.")

        for dv in [[.3,0,0],[-.3,0,0],[0,.3,0],[0,-.3,0],[0,0,.3],[0,0,-.3]]:
            fc = torch.zeros((self.batch_size, self.rigid_body_num, 3))
            fc[:, 0, :] = torch.tensor(dv)
            for _ in range(max(1, self.steps_per_sec // 10)):
                self.gym.apply_rigid_body_force_tensors(
                    self.sim, gymtorch.unwrap_tensor(fc), None, gymapi.ENV_SPACE)
                self.gym.simulate(self.sim)
                self.gym.fetch_results(self.sim, True)
                if self.viewer is not None:
                    self.gym.step_graphics(self.sim)
                    self.gym.draw_viewer(self.viewer, self.sim, True)

        self.gym.refresh_rigid_body_state_tensor(self.sim)
        end_pos  = rb_gpu[::self.rigid_body_num, :3].clone()
        distance = (end_pos - start_pos).norm(dim=-1)

        # Fix1: PenFilter用Phase1结束时的力，不用Phase0的力
        pen_mask_final = phase1_end_force > 300.0

        success_strict = (
            (distance < 0.05) &
            grasp_contact_mask.to(distance.device) &
            (~pen_mask_final.to(distance.device))
        )
        success_loose = (distance < 0.15) & (~pen_mask_final.to(distance.device))

        print("[Phase3] avg_disp=%.4fm" % distance.mean().item())
        print("[Phase3] strict(contact+disp<5cm): %d/%d" % (
            success_strict.sum().item(), self.batch_size))
        print("[Phase3] loose(disp<15cm):         %d/%d" % (
            success_loose.sum().item(), self.batch_size))

        success = success_strict

        self.gym.refresh_dof_state_tensor(self.sim)
        dof = gymtorch.wrap_tensor(
            self.gym.acquire_dof_state_tensor(self.sim)
        ).view(self.batch_size, -1, 2)[..., 0]
        return success, dof[:, self.isaac2urdf].cpu()

    def destroy(self):
        if self.viewer: self.gym.destroy_viewer(self.viewer)
        for e in self.envs: self.gym.destroy_env(e)
        self.gym.destroy_sim(self.sim)