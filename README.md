# DexGraspNet_o7

本仓库基于 DexGraspNet 进行二次开发：在原 DexGraspNet 的抓取生成/优化框架上，替换 ShadowHand 为自定义灵巧手 O7，并引入额外物理约束用于抓取姿态生成优化。

## 主要改动
- 手模型：接入 O7（mesh-based）手模型与关节限制
- SDF/距离计算：保持与原工程一致的符号约定与接口，面向 O7 做适配
- 抓取优化：在原能量项基础上加入/调整部分约束项（例如穿透、接触、关节、平衡等）

## 目录说明（与 O7 相关）
- `grasp_generation/main_o7.py`：O7 主入口
- `grasp_generation/utils/hand_model.py`：O7 手模型（FK/几何/采样）
- `grasp_generation/utils/energy.py`：能量项定义
- `grasp_generation/mjcf/o7_right/`：O7 MJCF、mesh、接触点与穿透点等配置

## 快速开始（示例）
以你本地环境为准，建议在 conda/venv 中安装依赖后运行：
```bash
cd grasp_generation
python3 main_o7.py --help
