"""
Last modified date: 2025.12.24
Author: DexGraspNet Fixer (Fixed: State Synchronization on Reject)
Description: Class Annealing optimizer
"""

import torch


class Annealing:
    def __init__(self, hand_model, switch_possibility=0.5, starting_temperature=18, temperature_decay=0.95, annealing_period=30,
                 step_size=0.005, stepsize_period=50, mu=0.98, device='cpu'):
        
        self.hand_model = hand_model
        self.device = device
        self.switch_possibility = switch_possibility
        self.starting_temperature = torch.tensor(starting_temperature, dtype=torch.float, device=device)
        self.temperature_decay = torch.tensor(temperature_decay, dtype=torch.float, device=device)
        self.annealing_period = torch.tensor(annealing_period, dtype=torch.long, device=device)
        self.step_size = torch.tensor(step_size, dtype=torch.float, device=device)
        self.step_size_period = torch.tensor(stepsize_period, dtype=torch.long, device=device)
        self.mu = torch.tensor(mu, dtype=torch.float, device=device)
        self.step = 0

        self.old_hand_pose = None
        self.old_contact_point_indices = None
        self.old_global_transformation = None
        self.old_global_rotation = None
        self.old_current_status = None
        self.old_contact_points = None
        self.old_grad_hand_pose = None
        # self.ema_grad_hand_pose = torch.zeros(self.hand_model.n_dofs + 9, dtype=torch.float, device=device)
        joint_dim = self.hand_model.hand_pose.shape[-1] if self.hand_model.hand_pose is not None else (self.hand_model.n_dofs + 9)
        self.ema_grad_hand_pose = torch.zeros(joint_dim, dtype=torch.float, device=device)

    def try_step(self):
        s = self.step_size * self.temperature_decay ** torch.div(self.step, self.step_size_period, rounding_mode='floor')
        step_size = torch.zeros(*self.hand_model.hand_pose.shape, dtype=torch.float, device=self.device) + s

        self.ema_grad_hand_pose = self.mu * (self.hand_model.hand_pose.grad ** 2).mean(0) + \
            (1 - self.mu) * self.ema_grad_hand_pose

        hand_pose = self.hand_model.hand_pose - \
            step_size * self.hand_model.hand_pose.grad / (torch.sqrt(self.ema_grad_hand_pose) + 1e-6)
        batch_size, n_contact = self.hand_model.contact_point_indices.shape
        switch_mask = torch.rand(batch_size, n_contact, dtype=torch.float, device=self.device) < self.switch_possibility
        contact_point_indices = self.hand_model.contact_point_indices.clone()
        contact_point_indices[switch_mask] = torch.randint(self.hand_model.n_contact_candidates, size=[switch_mask.sum()], device=self.device)
        # batch_size, n_contact = self.hand_model.contact_point_indices.shape
        # contact_point_indices = self.hand_model.contact_point_indices.clone()

        # # 前期冻结 contact，先把手拉近；中后期再小概率换点
        # if self.step < 400:
        #     cur_switch = 0.0
        # elif self.step < 1500:
        #     cur_switch = min(float(self.switch_possibility), 0.03)
        # else:
        #     cur_switch = min(float(self.switch_possibility), 0.08)

        # if cur_switch > 0.0 and self.hand_model.n_contact_candidates > 0:
        #     switch_mask = (
        #         torch.rand(batch_size, n_contact, dtype=torch.float, device=self.device)
        #         < cur_switch
        #     )
        #     if switch_mask.any():
        #         contact_point_indices[switch_mask] = torch.randint(
        #             self.hand_model.n_contact_candidates,
        #             size=[int(switch_mask.sum().item())],
        #             device=self.device,
        #         )


        self.old_hand_pose = self.hand_model.hand_pose
        self.old_contact_point_indices = self.hand_model.contact_point_indices
        self.old_global_transformation = self.hand_model.global_translation
        self.old_global_rotation = self.hand_model.global_rotation
        self.old_current_status = self.hand_model.current_status
        self.old_contact_points = self.hand_model.contact_points
        self.old_grad_hand_pose = self.hand_model.hand_pose.grad
        
        # 注意：这里调用 set_parameters 会自动更新 hand_model.current_full_joints
        self.hand_model.set_parameters(hand_pose, contact_point_indices)

        self.step += 1

        return s

    def accept_step(self, energy, new_energy):
        batch_size = energy.shape[0]
        temperature = self.starting_temperature * self.temperature_decay ** torch.div(self.step, self.annealing_period, rounding_mode='floor')

        alpha = torch.rand(batch_size, dtype=torch.float, device=self.device)
        accept = alpha < torch.exp((energy - new_energy) / temperature)

        with torch.no_grad():
            reject = ~accept
            
            # 1. 恢复基础 Pose
            self.hand_model.hand_pose[reject] = self.old_hand_pose[reject]
            
            # 2. 恢复接触点
            self.hand_model.contact_point_indices[reject] = self.old_contact_point_indices[reject]
            self.hand_model.contact_points[reject] = self.old_contact_points[reject]
            
            # 3. 恢复全局变换
            self.hand_model.global_translation[reject] = self.old_global_transformation[reject]
            self.hand_model.global_rotation[reject] = self.old_global_rotation[reject]
            
            # # 4. [核心修复] 必须同步恢复 current_full_joints
            # # 否则 energy.py 计算 E_joints 时会使用 reject 前的错误关节状态
            # # 手动调用 expand_active_to_full 来刷新它
            # self.hand_model.current_full_joints[reject] = self.hand_model.expand_active_to_full(self.hand_model.hand_pose[reject, 9:])
            
            # # 5. 恢复 FK 状态 (transforms)
            # # 这里可以用 full_joints 驱动 forward_kinematics，或者直接用 old_status（如果有深拷贝）
            # # 由于 old_current_status 未必是深拷贝，这里重新算一遍 FK 最安全
            # self.hand_model.current_status = self.hand_model.chain.forward_kinematics(self.hand_model.current_full_joints)
            
            # 4. restore current_full_joints according to current optimization space
            joint_block = self.hand_model.hand_pose[reject, 9:]

            if joint_block.shape[-1] == self.hand_model.n_dofs:
                restored_full = self.hand_model.expand_active_to_full(joint_block)
            elif joint_block.shape[-1] == self.hand_model.n_full_dofs:
                restored_full = torch.clamp(
                    joint_block,
                    min=self.hand_model.full_joints_lower,
                    max=self.hand_model.full_joints_upper
                )
            else:
                raise ValueError(
                    f"Unexpected joint dim in reject restore: {joint_block.shape[-1]}"
                )

            self.hand_model.current_full_joints[reject] = restored_full

            # 5. recompute FK from restored full joints
            self.hand_model.current_status = self.hand_model.chain.real_chain.forward_kinematics(
                self.hand_model.current_full_joints
            )
            
            # 6. 恢复梯度
            if self.hand_model.hand_pose.grad is not None:
                self.hand_model.hand_pose.grad[reject] = self.old_grad_hand_pose[reject]

        return accept, temperature

    def zero_grad(self):
        if self.hand_model.hand_pose.grad is not None:
            self.hand_model.hand_pose.grad.data.zero_()