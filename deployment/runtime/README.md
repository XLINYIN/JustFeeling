# 感知与称量智能体依赖目录

这个目录只保存依赖清单，不创建或修改 Python 环境。目标设备可以根据要运行的功能选择清单，避免复制当前服务器中 244 个包的完整环境。

当前 10243 的参考环境是 Python 3.12.13，版本基准如下：

```text
torch          2.10.0+cu128
numpy          2.5.2
scipy          1.17.0
ruckig         0.19.4
warp-lang      1.13.0
isaacsim       6.0.0.0
isaaclab       6.1.14
isaaclab-physx 1.1.3
```

## 按用途安装

实机感知推理只需要 PyTorch。随机动作生成器本身只使用 Python 标准库；它生成动作后，`predict_endpoint.py` 才需要 PyTorch。

```bash
pip install -r requirements_perception_inference.txt
```

感知模型训练使用：

```bash
pip install -r requirements_perception_training.txt
```

称量 SAC 的无仿真部分使用：

```bash
pip install -r requirements_weighing_core.txt
```

称量环境、endpoint 采集和 Isaac 仿真需要先安装与目标设备匹配的 Isaac Sim，再安装或配置 Isaac Lab。它们不是普通 PyPI 依赖，不能用一个简单的 pip 清单替代：

```text
Isaac Sim 6.0.0.0
Isaac Lab 对应版本
isaaclab_physx 1.1.3
warp-lang 1.13.0
ruckig 0.19.4
```

这些运行时提供 `omni.*`、`carb`、`pxr` 和 PhysX Python 模块。目标设备上应使用 Isaac Lab 的 Python 启动方式运行称量环境，不要在普通系统 Python 中单独 pip 安装这些模块。

## 需要安装的最小集合

| 功能 | 必需包 | 代码入口 |
|---|---|---|
| 随机试探动作生成 | Python 3.12 标准库 | `deployment/perception/random_probe_generator.py` |
| 感知实机推理 | PyTorch | `deployment/perception/predict_endpoint.py` |
| 感知训练 | PyTorch、NumPy | `perception/train_aor_latent.py` |
| 称量 SAC 核心 | PyTorch、NumPy | `weighing/sac_agent.py` |
| 称量仿真 | 上述包、SciPy、Ruckig、Warp、Isaac Sim、Isaac Lab、Isaac Lab PhysX | `weighing/run_isaac_ratio_sac.py` |

`openpyxl` 是可选包。当前 `powder_catalog.py` 在没有它时会使用标准库 XLSX 解析器；新的 endpoint JSONL 清单不需要 `openpyxl`。

## 版本和 CUDA

清单中的 PyTorch 版本只表示当前服务器的参考版本。另一台设备必须安装与自身 CUDA 驱动和 GPU 匹配的 PyTorch wheel；H100 服务器使用的是 CUDA 12.8 构建。不要为了复制 `+cu128` 强行覆盖另一台设备已有的兼容 CUDA 版本。

`requirements_isaaclab_runtime.txt` 是版本记录，不是普通 pip 安装命令。Isaac Sim 和 Isaac Lab 应按照 NVIDIA/Isaac Lab 的安装方式部署，然后用 `python verify_runtime.py` 检查导入。

## 检查脚本

```bash
python deployment/runtime/verify_runtime.py
```

脚本会区分感知推理、感知训练、称量核心和 Isaac 仿真导入结果。缺少 Isaac Sim 时，感知部分仍可通过，称量仿真部分会单独报告缺失。
