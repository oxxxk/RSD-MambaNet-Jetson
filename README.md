# RSD-MambaNet on Jetson

**多时相 SAR 影像生成与端侧推理加速** · [研究代码]](https://github.com/oxxxk/RSD-MambaNet) · [做了哪些优化](benchmarks.md) · [复现与代码入口](reproduce.md)

在 Jetson Orin Nano Super 的 15 W 模式下，处理一幅 926 × 825 双波段影像的中位耗时从 **21.39 秒降至 8.64 秒**。同一块板上，TensorRT FP16 相对 PyTorch FP16 加速 **2.47 倍**。

仓库收录项目首页、成图示例、实测数据和复现说明。

## 原始 SAR、云端 PyTorch 与 Jetson 成图

海南，2024 年 8 月 10–15 日窗口。左列是 8 月 12 日的 Sentinel-1 实际观测，中列是云端 PyTorch 生成图，右列是 Jetson TensorRT FP16 生成图。上排展示整图，下排放大同一个黄框。

![原始 Sentinel-1 VV、云端 PyTorch 和 Jetson TensorRT FP16 的整图与局部放大](cloud-august-VV.png)

[切换到 VH](cloud-august-VH.png) · [统一输出尺度的 VV 对照](cloud-common-VV.png)

三列使用同一地理网格和 −25 至 0 的显示区间。原始日影像保留原有数值尺度，统一尺度版本的左列使用项目导出的 RAW 观测参考。

Jetson 生成时隐藏了当期观测，云端成图的掩码和后处理设置待确认。

## Jetson 上快了多少

![同一 Jetson 15 W 模式下 PyTorch 和 TensorRT 的整图耗时及峰值进程内存](benchmark.png)

测速使用海南 2024 年 1 月 1 日的缺测窗口。两组均用 FP16、64 × 64 分块、重叠 16 像素、Batch 1，每幅图处理 360 个分块。每组测三轮，包含数据准备、传输、推理、拼接、后处理和写盘，排除进程启动与模型加载。

| 同板方案 | 整图中位数 | 模型阶段中位数 | 相对 PyTorch FP16 的 MAE，VV / VH |
| --- | ---: | ---: | ---: |
| PyTorch FP16 | 21.39 s | 19.89 s | 参考 |
| **TensorRT FP16** | **8.64 s** | **6.79 s** | **0.050 / 0.038 dB** |

本表的速度和 MAE 均来自 1 月 1 日的同板 FP16 对照。

[查看每项优化的实测效果](benchmarks.md)

## 从模型到成图

![部署框架图，先从 PyTorch 导出 ONNX 并在 Jetson 构建 TensorRT 引擎，然后分块推理，拼接和写出 GeoTIFF，另用相同输入对照 Python 与 C++ 的五路输出](deployment-pipeline.png)

[部署脚本与复现步骤](reproduce.md) · [原模型与数据说明]](https://github.com/oxxxk/RSD-MambaNet)

