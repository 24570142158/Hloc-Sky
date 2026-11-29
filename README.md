# HLoc 实时定位：11 月 27 日跟踪基线 + 地图绑定修复

**环境：** Windows x64，Conda 环境名 `hloc-sky`。HLoc 由上游仓库下载到本项目直接导入，不需要用 pip 安装 HLoc。安装、权重准备和自查见[环境部署](docs/conda-deployment.md)。

使用本目录的 `run_point_cloud_live.bat`。原默认点云不在时，在本机布局下尝试 `COLMAP-Sky/Map/test2/fused.ply`；也可用“选择 PLY”打开其他点云。

开始截取后，定位窗口置顶；预览和定位通过 Windows Graphics Capture 按所选窗口句柄读取游戏客户区，不需要让游戏保持前台，也不回退为桌面截图。停止截取即取消置顶。目标需要保持打开且未最小化。旧环境升级时，先在 `hloc-sky` 中运行 `python -m pip install windows-capture==2.0.1`，然后重启定位工具。

点云可以单独显示。定位则要求与该 PLY 和相邻 `sparse/0` 模型匹配的参考缓存；只有原默认地图可使用旧的固定参考库。若未建缓存但有稀疏模型，选择 PLY 时可指定建图原始图片准备参考。切换地图会停止当前截取并清除原图坐标。重新开始截取后，灰色标记及“上次”坐标表示最近的已知位置，不是当前成功定位。

逐帧光流与几何校验保留原实现；后台地图匹配在跟踪稳定时优先补点，失锁时优先恢复当前帧的位置。无需专用 test2 启动脚本。

[模块说明：地图、定位与跟踪](docs/live-localization-modules.md)

## CUDA：优先取得更多可定位的地图点

照常启动即可：有 CUDA 时使用原始 1280×720 查询灰度图、最多 3072 个 SuperPoint 特征和混合精度匹配。对已有地图也生效。优先合并前 3 张参考图的匹配；单张已有至少 220 个分布足够广的内点可提前返回。前三张未解出时继续检索。最终只保留通过原有几何校验、像素与三维点均不重复的对应，不改变光流或 PLY 显示点数。

CPU 继续使用轻量配置。如果显存紧张或更在意响应时间，可在启动前用 PowerShell 设置 `$env:HLOC_LIVE_PROFILE = 'baseline'`；恢复自动选择用 `$env:HLOC_LIVE_PROFILE = 'auto'`。

若要增加**参考库本身的三维点**，可在 `hloc-sky` 环境用原始建图图片另建高密度缓存：

```powershell
python run_hloc.py --prepare --dense-map --ply "D:\maps\test2\fused.ply" --images "D:\datasets\test2\images"
```

这会按 1280 长边、每图最多 4096 个特征、最多 20 张共视邻图重新匹配和三角化，消耗额外显存、时间和磁盘。成功后重新选择 PLY 即使用新库。不会改写原始 PLY、COLMAP 模型或旧特征文件。

复测自己的视频（同一 `--ply` 与 `--video` 分别运行 `baseline`、`auto`）：

```powershell
python tools/bench_map_points.py --ply "D:\maps\test2\fused.ply" --video "D:\clips\query.mp4" --frames 0 150 300 450 600
python tools/bench_map_points.py --ply "D:\maps\test2\fused.ply" --video "D:\clips\query.mp4" --replay 300
```

第一行测每次独立定位的有效点、耗时和重投影误差；第二行按视频帧率运行跟踪，把未定位的帧计作零点。独立定位得到更多点，并不保证连续跟踪的每一帧都有更多点。

## 失锁后的响应

失锁时不再等下一次定时补点。已经完成的匹配仍可尝试追到当前帧；尚未完成的旧补点会被取消，不并发堆积 CUDA 任务。如果最近两秒有匹配成功的参考图，先在新画面上快速验证最多两张，得到合格位姿就开始跟踪，不等凑满点数。未命中时，取新帧做全图检索，避免镜头跳转后一直围着旧位置找。恢复后自动切回常规补点。参考特征的 GPU 缓存按地图隔离，张量总量上限为 32 MiB。

用上面的 `--replay` 命令复测：`first_fix_ms` 是首次定位，不算失锁；`recovered_ms` 列出每次从首次无位姿到再次输出当前帧位姿的实测毫秒数；`unrecovered_tail_ms` 单列视频结束时仍未恢复的时段。连续失锁、快速切场景和无地图覆盖不是同一种情况，不保证固定恢复时间。
