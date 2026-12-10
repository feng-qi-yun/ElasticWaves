# ElasticWaves: 一维多层声子晶体弹性波带隙正演计算与深度学习逆向设计

南京航空航天大学《弹性波漫谈》期末大作业（代码、实验结果与论文全文）。

## 核心内容

- **物理求解器 (`src/physics/`)**：
  - [tmm.py](src/physics/tmm.py)：向量化一维多层声子晶体传递矩阵法（TMM）与有限周期透射谱求解器
  - [pwe.py](src/physics/pwe.py)：平面波展开法（PWE）广义 Hermite 本征值求解器（纯 NumPy Cholesky 约化）
  - [verify_physics.py](src/physics/verify_physics.py)：均匀介质极限、矩阵幺模性（$\det\mathbf{T}=1$）、二面体群 $D_{20}$ 对称性及 PWE-TMM 截断收敛对比
- **深度学习代理与逆向设计 (`src/ai/`)**：
  - [dataset.py](src/ai/dataset.py)：基于 $D_{20}$ 规范代表元去重的 12,000 组零泄露一维多层声子晶体数据集生成
  - [models.py](src/ai/models.py)：`MLP`、`CNN-Zero`、`CNN-Circular`、`CNN-Dihedral` 正向代理模型与 `Direct-Inverse` / `Tandem-STE` 逆向生成器
  - [train_and_eval.py](src/ai/train_and_eval.py)：完整正向消融、样本规模敏感性、200 组测试目标精确 TMM 物理回代验证及 3 类定制工程带隙逆向设计
- **可视化与论文 (`src/viz/`, `paper/`)**：
  - [plot_figures.py](src/viz/plot_figures.py)：自动生成 7 张 300 DPI 论文插图（PDF + PNG）
  - [export_docx.py](src/export_docx.py)：一键同步生成排版规范的 Word (`.docx`) 提交版本
  - `paper/main.tex` / `paper/main.pdf` / `paper/main.docx`：完整课程论文（含 27 篇 GB/T 7714 文献）

## 快速复现

```bash
uv venv .venv
uv pip install --python .venv/bin/python torch numpy matplotlib python-docx
python run_all.py
```
