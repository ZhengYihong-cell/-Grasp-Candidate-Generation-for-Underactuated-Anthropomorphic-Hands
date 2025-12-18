import os
import numpy as np
import torch
from torch.utils.data import Dataset

class DexGraspDataset(Dataset):
    """
    一个最基础的 DexGraspNet 数据集封装，只读 qpos 和 scale。
    后面你可以按需要往 __getitem__ 里加 object 点云、score 等。
    """
    def __init__(self, root_dir, split_ratio=1.0):
        """
        root_dir: DexGraspNet-main 根目录
        split_ratio: 使用多少比例的数据（1.0 表示全部）
        """
        self.root_dir = root_dir
        self.data_dir = os.path.join(root_dir, "data", "dataset")

        # 收集所有 .npy 文件
        all_files = [f for f in os.listdir(self.data_dir) if f.endswith(".npy")]
        all_codes = [f[:-4] for f in all_files]

        # 这里只是简单地按比例裁掉尾部
        n_use = int(len(all_codes) * split_ratio)
        self.grasp_codes = all_codes[:n_use]

        # 为了快速索引，把 “(文件, index_in_file)” 展平成一个大列表
        self.index_map = []
        for code in self.grasp_codes:
            path = os.path.join(self.data_dir, code + ".npy")
            data = np.load(path, allow_pickle=True)
            for i in range(len(data)):
                self.index_map.append((code, i))

        print("DexGraspDataset: 总抓取数量:", len(self.index_map))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        code, local_idx = self.index_map[idx]
        path = os.path.join(self.data_dir, code + ".npy")
        grasp_data = np.load(path, allow_pickle=True)
        g = grasp_data[local_idx]

        qpos = g["qpos"]
        scale = g.get("scale", 1.0)
        score = g.get("score", 0.0)

        # 按 quick_example 的顺序组 hand_pose（这里只示意，不做 6D 编码）
        # TODO: 你可以在这里把旋转做 6D 编码，把关节做 cos/sin 展开
        # 目前简单图方便，直接把 qpos 的值按固定顺序拼起来:

        # 注意：这里你需要根据自己的需要定义 DOF 顺序
        names = list(qpos.keys())
        values = [float(qpos[n]) for n in names]
        hand_pose = torch.tensor(values, dtype=torch.float32)

        sample = {
            "grasp_code": code,
            "index_in_obj": local_idx,
            "hand_pose": hand_pose,
            "scale": torch.tensor(scale, dtype=torch.float32),
            "score": torch.tensor(score, dtype=torch.float32),
            "dof_names": names,   # 方便调试
        }
        return sample
