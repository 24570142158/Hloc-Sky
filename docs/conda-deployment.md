# Windows 环境部署：hloc-sky

适用：Windows x64，项目根目录，Anaconda Prompt 或已初始化 Conda 的 PowerShell。GUI 依赖 Win32 和 Tk。项目代码、Conda 环境和地图缓存互相独立；不要把环境或缓存提交到 Git。以下两种部署方式二选一。已部署的机器可直接跳到第 3 节。

## 1. 新机器：创建环境并安装依赖

```bat
conda env create -f environment.yml
conda activate hloc-sky
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

`environment.yml` 创建 Python 3.11、Tk、Git 和 pip 基础环境，不会自动安装 GPU 或下载模型。上面是与本机旧环境相同的 PyTorch / torchvision CUDA 12.8 组合；应使用支持该组合的 NVIDIA 驱动。没有可用 NVIDIA GPU 时，将上述 pip 命令的索引改为 `https://download.pytorch.org/whl/cpu`，不要同时装两个版本。

**HLoc 是项目中的外部源码，不通过 pip 安装。** 下载主仓库，并只初始化当前流程使用的 SuperPoint 子模块。目录名要与命令一致。若本项目已经有完整源码和这个子模块，跳过下面两条 Git 命令；不要覆盖已有目录。

```bat
git clone https://github.com/cvg/Hierarchical-Localization.git Hierarchical-Localization-master
git -C Hierarchical-Localization-master submodule update --init --recursive third_party/SuperGluePretrainedNetwork
```

然后在 `hloc-sky` 安装当前定位/建图路径所需的 Python 库。LightGlue 是单独的匹配器库，不是 HLoc；用 `--no-deps` 只安装其程序包，其在本项目中的运行依赖由前一步的 PyTorch 和下面的清单提供，不额外拉取绘图等功能的依赖。此精简配方不面向上游所有示例或可视化工具，`pip check` 可能报告上游声明的非本项目必需项；用第 3 节的导入检查验证实际路径。

```bat
python -m pip install -r requirements-runtime.txt
python -m pip install --no-deps "lightglue @ git+https://github.com/cvg/LightGlue.git"
```

`hloc_source.py` 只在当前 Python 进程中设置源码目录，不要求全局 `PYTHONPATH`，也不需要 `pip install -e`。仓库忽略外部源码目录；部署新机器时需要再次下载。当前配方不是上游源码或第三方包的完整版本锁。

## 2. 原机器：复用已有的项目环境

仅在 `conda env list` **没有** `hloc-sky`，且旧 `.hloc-env` 可用时执行。旧环境不删除；命名环境占用额外磁盘。若离线克隆提示找不到包，需要让 Conda 使用原包缓存，或改用第 1 节。

```bat
conda create -n hloc-sky --clone .\.hloc-env
conda activate hloc-sky
python -m pip uninstall -y hloc
```

最后一步仅移除从旧环境克隆过来的 HLoc 安装登记（如果存在），不删除项目内的源码。仍需有第 1 节指定的源码和 SuperPoint 子模块。无需复制 `.hloc-cache`，重复运行不会获得一份新地图。

## 3. 检查、权重和启动

```bat
conda activate hloc-sky
python tools/check_env.py
```

检查器显示解释器、CUDA 设备和两项项目权重的状态；它不下载权重，也不等同于端到端定位成功。已有完整 `.hloc-cache` 的机器无需重新下载。新机器若提示 `missing`，联网执行下行，让模型用官方加载器将权重写入本项目的缓存，然后再检查一次：

```bat
python -c "from hloc_source import use_project_hloc; use_project_hloc(); from run_hloc import CACHE; import torch; torch.hub.set_dir(str(CACHE/'torch'/'hub')); from hloc.extractors.netvlad import NetVLAD; from lightglue import LightGlue; NetVLAD({}); LightGlue(features='superpoint')"
```

```bat
python tools/check_env.py
.\run_point_cloud_live.bat
```

启动器会使用激活的 `hloc-sky`；若未激活且 PATH 上能找到 Conda，启动器会调用 `conda run -n hloc-sky`。若双击提示找不到 Conda，请在 Anaconda Prompt 中进入本项目再运行。地图准备子进程使用同一环境下的 `python.exe`。

**验证地图与验证环境是两件事。** 无地图也能检查环境；定位需要选定的 PLY、相邻 `sparse/0` 和对应特征缓存。不要拿别人的绝对路径或改名的缓存当成本机配置。新地图可以在窗口里选择重建使用的原图，或按下面格式准备（路径换成自己的）：

```bat
python run_hloc.py --prepare --ply "D:\maps\test2\fused.ply" --images "D:\datasets\test2\images"
```
