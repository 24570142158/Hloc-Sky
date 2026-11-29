# HLoc 实时定位：11 月 27 日跟踪基线 + 地图绑定修复

**环境：** Windows x64，Conda 环境名 `hloc-sky`。HLoc 由上游仓库下载到本项目直接导入，不需要用 pip 安装 HLoc。安装、权重准备和自查见[环境部署](docs/conda-deployment.md)。

使用本目录的 `run_point_cloud_live.bat`。原默认点云不在时，在本机布局下尝试 `COLMAP-Sky/Map/test2/fused.ply`；也可用“选择 PLY”打开其他点云。

点云可以单独显示。定位则要求与该 PLY 和相邻 `sparse/0` 模型匹配的参考缓存；只有原默认地图可使用旧的固定参考库。若未建缓存但有稀疏模型，选择 PLY 时可指定建图原始图片准备参考。切换地图会停止当前截取并清除原图坐标。重新开始截取后，灰色标记及“上次”坐标表示最近的已知位置，不是当前成功定位。

`TrackingSession` 和逐帧跟踪沿用 2026-11-27 优化前实现；仅地图准备、显示和定位参考选择恢复为支持多地图的行为。无需专用 test2 启动脚本。

[模块说明：地图、定位与跟踪](docs/live-localization-modules.md)
