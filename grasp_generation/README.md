V0.1版本说明：
1. 原代码采用的hand_model和object_model分别计算手到物体和物体到手的具体，但是o7的手是非闭合的，采用hand_model会直接跑飞，现在全部采用object_model.cal_dis

2. 文章采用手动取点140个接触点。本工程使用脚本生成：在确定少数穿透点之后(基于手指关节选取)，再结合骨骼解剖原理，以及穿透点的坐标系重建，并加入适当的过滤条件和FPS，得到合适且足够数量的接触点

3. 结合第一点，目前的energy的代码有所调整

4. 原代码手的坐标系定义与o7有所区别：这是一只右手！蓝色Z轴从手掌根指向四指。红色X轴垂直手掌，由手背指向手掌心朝外。绿色Y轴由四指指向大拇指方向。在初始化代码，手动将o7旋转，与原ShadowHand
   对齐坐标系。旋转之后的坐标系可以参考verify_o7.html

5. 验证使用的KaolinSDF为内正外负，统一计算正负标准

6. 最终验证改善之后的脚本运行极快，1000步完全足够生成差不多的抓取姿态。原因解释：
   1) 静态计算 VS 动态计算
      1) 旧方案 (Hand SDF)： 我们是拿“物体表面的点”去问“手”。因为手是关节体 (Articulated Object)，每一毫秒它的姿态都在变，网格都在动。计算机必须实时重算这个动态网格的 SDF 场，或者进行复杂的射线检测，这对 GPU 是极大的负担。
      2) 新方案 (Object SDF)： 我们是拿“手表面的点”去问“物体”。物体是刚体，它是不会变形的！ 它的 SDF 场只需要在第 0 步计算一次，之后几十万次查询都是直接查表或极快的线性插值。这就像是从“每次都要做高数题”变成了“直接翻答案书”。
   2) 计算复杂度降低：
      ObjectModel 使用的底层库通常对静态刚体的 SDF 查询做了极致的 CUDA 优化。避免了无用功： 之前的手部模型可能因为 Mesh 不封闭或其他问题，导致计算量大且结果还是错的（全正数）。现在用了标准的物体 SDF，计算路径最短，效率最高。
   3) 显存解放：
      动态计算手部 SDF 需要大量的显存来存储中间梯度和网格状态。现在这些显存被释放出来了。

V1.1版本说明：

1. 在原来基础上，增加了对于5个物体的抓取，并且分别对不同的物体绘制了能量曲线图
    python3 main_o7.py --use_all_objects
    python3 plot_energy.py

2. 通过以下代码对抓握姿态进行可视化，obj_idx 为物体索引，idx 为抓取姿态索引
    python3 visualize_o7_contacts.py --obj_idx 4 --idx 0 --show_candidates

V1.1.1版本说明：

1. 基于URDF，将o7的欠驱动的主从系数和Limit写入到代码(代码有大改)

2. 引入"对指约束"：强制要求：拇指的施力方向（法线）必须与其余四指的施力方向相反。新增 E_opp(Opposition Energy)，计算拇指法线与其他手指法线的夹角，如果不相对（夹角小于 180度），就给予惩
   罚

3. 直接在energy文件将权重进行了归一化，所以外部的权重系数相较于之前小了很多

4. python main_o7.py \
  --batch_size 32 \     
  --n_iter 4000 \
  --step_size 0.005 \
  --starting_temperature 20.0 \
  --temperature_decay 0.998 \
  --w_dis 5.0 \
  --w_pen 0.1 \
  --w_spen 10.0 \
  --w_fc 200.0 \
  --w_opp 100.0 \
  --w_joints 1.0

5. python main_o7.py   --batch_size 512   --n_iter 3000   --step_size 0.005   --starting_temperature 20.0   --temperature_decay 0.998   --w_dis 1000.0   --w_pen 10.0   --w_spen 10.0   --w_fc 200.0   --w_opp 50.0   --w_joints 1.0

6. python scripts/validate_grasps.py \
  --grasp_path ../data/experiments/o7_init_sync/latest/results \
  --object_code core-cellphone-1105c21040f11b4aec5c418afd946fad \
  --mesh_path ../data/meshdata \
  --gpu 0 \
  --val_batch 128

7. python scripts/validate_grasps.py \
  --grasp_path ../data/experiments/o7_init_sync/latest/results \
  --object_code core-cellphone-1105c21040f11b4aec5c418afd946fad \
  --mesh_path ../data/meshdata \
  --gpu 0 \
  --index 0
