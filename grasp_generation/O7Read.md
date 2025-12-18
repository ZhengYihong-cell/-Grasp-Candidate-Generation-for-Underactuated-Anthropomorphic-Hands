MJCF: /home/zyh/Projects/DexGraspNet/DexGraspNet-main/grasp_generation/mjcf/o7_right/o7_right_mjcf.xml

检测到自由度 (DOFs): 17

这是一只右手！蓝色Z轴从手掌根指向四指。红色X轴垂直手掌，由手背指向手掌心朝外。绿色Y轴由四指指向大拇指方向。

Mesh links found: ['hand_base_link', 'thumb_metacarpals_base1_child', 'thumb_metacarpals_base2_child', 'thumb_metacarpals_child', 'thumb_proximal_child', 'thumb_distal_child', 'index_proximal_child', 'index_middle_child', 'index_distal_child', 'middle_proximal_child', 'middle_middle_child', 'middle_distal_child', 'ring_proximal_child', 'ring_middle_child', 'ring_distal_child', 'pinky_proximal_child', 'pinky_middle_child', 'pinky_distal_child']

1) 从你的 HandModel 代码倒推：点的 shape / 坐标系 / 语义
1.1 contact candidates（contact_points_o7.json）

你在 set_parameters() 里做了：

JSON 读入到 self.mesh[link]["contact_candidates"]，这是link 局部坐标系下的点（而且必须跟 self.mesh[link]["vertices"] 同一个局部系，因为 vertices 已经 visual.offset 过）。

运行时用 contact_point_indices 从 self.contact_candidates 取点：

self.contact_candidates[self.contact_point_indices] 得到 (B, N_c, 3)

然后对每个点用 current_status[link].get_matrix() 做 link local → hand root，再用 global_rotation + global_translation 做 hand root → world。

最终 self.contact_points 是 world 坐标系，shape 是 (B, N_c, 3)。

这个 self.contact_points 会喂给 object_model.cal_distance(self.contact_points)，所以必须是 world 坐标。

因此 contact_points_o7.json 必须是：

以 link_name 为 key（必须严格等于 self.chain 里的 link 名，比如 index_distal_child 这种）

value 是 (K,3) 的点，且点的坐标是该 link 的局部坐标系（与 mesh vertices 一致）

单位必须与 mesh 一致（你会自动 mm→m）

你之前 verify 里出现 “contact candidates 的 hand SDF 距离 0.3m 级别” 那种情况，99% 是点不在同一局部系（例如你生成点时把某些 FK/offset 又多乘了一次，或者 link 名对不上导致用错变换）。

1.2 penetration keypoints（penetration_points_o7.json）

你 self_penetration() 的逻辑非常关键：

把所有 keypoints（link local）FK 到 world：points_world 形状 (B,K,3)

然后 对所有点两两距离做阈值罚：
E_spen = sum( max(0, 0.02 - ||pi - pj|| ) )

注意：它没有排除同一 link 内部点对，也没有排除相邻 link。

这意味着：
只要你在同一个 link 上放了两个点，而它们距离 < 2cm，那么 E_spen 永远爆炸（哪怕手完全没自碰）——这就是你之前 “pair<2cm 很多，E_spen 假阳性” 的根因。

所以在不改 self_penetration 的前提下，penetration 点必须满足：

同一 link 内任意两点距离 必须 ≥ 2cm（否则常驻惩罚）

并且尽量不要在“父子相邻 link 的关节附近”放点（否则闭合时很容易 <2cm）

这会直接导向一个很实用的策略：

✅ penetration 只放在：掌根(hand_base_link) + 各手指 distal（指尖段） +（可选）拇指 distal
这样既能防止“手指互插/穿掌”，又不会在同指相邻关节处制造大量 <2cm 的假阳性。


可视化内容大幅增强（你现在图里那套点我也保留并扩展）：

手 mesh（灰）、物体 mesh（蓝）

手表面采样点（黄，可选）

contact candidates（绿，支持按 whole-hand SDF 上色）

selected contact_points（红：真正参与 contact_points 的那批点）

penetration keypoints（紫，可选）

penetration 违规 pair 连线（红线，可选）

candidates → object 近似最近点连线（青线，可选）

世界/手根坐标轴（RGB，可选）

可选导出 scene（glb）

关节上限如下（rad）：

拇指

thumb_cmc_roll：0 ～ 1.1339

thumb_cmc_yaw：0 ～ 1.9189

thumb_cmc_pitch：0 ～ 0.5146

thumb_mcp：0 ～ 0.7152

thumb_ip：0 ～ 0.7763

食指/中指/无名指/小指（四指一致，只有 DIP 上限略不同）

*_mcp_pitch：0 ～ 1.3607

*_pip：0 ～ 1.8317

index_dip：0 ～ 0.6380

middle/ring/pinky_dip：0 ～ 0.6280

--eps_out 0.0008 --eps_target 0.0008 --d_max 0.003 \
--overlap_eps 0.0 --base_overlap_eps 0.0003 --sign_fix_cap 0.01

1）验证 1 个 neutral + 1 个 flex + 3 个 random（推荐）
python3 verify_o7_points_quality.py --device cuda \
  --outside_ignore_base \
  --overlap_eps 0.0 --base_overlap_eps 0.0003 \
  --sign_fix_cap 0.01 \
  --poses neutral,flex,random --random_k 3 --seed 0

2）只验证 neutral + flex
python3 verify_o7_points_quality.py --device cuda \
  --outside_ignore_base --overlap_eps 0.0 --base_overlap_eps 0.0003 \
  --sign_fix_cap 0.01 \
  --poses neutral,flex

3）只随机验证 10 个姿态（快速压力测试）
python3 verify_o7_points_quality.py --device cuda \
  --outside_ignore_base --overlap_eps 0.0 --base_overlap_eps 0.0003 \
  --sign_fix_cap 0.01 \
  --poses random --random_k 10 --seed 123

python3 visualize_o7_contacts.py --idx 2   --show_candidates --color_candidates_by_sdf   --show_contacts   --show_pen --show_pen_pairs --pen_thr 0.02   --link_to_object --max_links 150 --link_dist_max 0.08