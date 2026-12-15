# 代码入口与复现方法

[返回首页](README.md) · [实验记录](benchmarks.md)

## 部署工程中已有的入口

以下路径相对于 RSD-MambaNet-Jetson 工程根目录。展示包提供图、结果和制图工具。执行模型推理仍需要部署工程、匹配的权重、数据与设备环境。

| 要完成的工作 | 对应文件 |
| --- | --- |
| 对照原模型和部署版 | `original_code/gan_model.py`、`original_code/gan_model_deploy.py` |
| 只替换扫描实现做验证 | `benchmark_scan_ablation.py` |
| 导出模型、构建引擎、验证真实分块 | `export_onnx.py`、`build_trt.py`、`validate_trt.py` |
| 分块推理、拼图和 GeoTIFF 输出 | `export_s1_jetson.py`、`trt_runner.py` |
| 生成留出观测的测试图 | `evaluate_holdout.py` |
| 跑五组方案、保存原始耗时 | `scripts/run_board_option_study.sh`、`summarize_board_option_study.py` |
| C++ 与 Python 结果对照 | `cpp/main.cpp`、`make_cpp_fixture.py`、`validate_cpp.py` |
| 文件恢复及回归 | `check_operational.py`、`run_regression.py` |

## 复现一个留出窗口

下面命令在部署工程根目录运行。使用独立的新输出目录，替换数据路径。需先按工程说明准备权重、环境并在 Jetson 构建匹配的 FP16 引擎。

```bash
python3 evaluate_holdout.py --mem-root /data/mem \
  --reference-tif /data/reference_hainan_2024.tif \
  --precision fp32 --date 2024-08-10 --output-root results/aug_torch

python3 evaluate_holdout.py --mem-root /data/mem \
  --reference-tif /data/reference_hainan_2024.tif \
  --engine results/rsdmamba_tile64_fp16.engine --precision fp16 \
  --date 2024-08-10 --output-root results/aug_trt
```

把两个输出目录中 `products/2024-08-10/海南/2024/` 下的 GAN.tif 分别作为预测输入。观测参考来自未遮蔽数据按项目尺度导出的 RAW.tif。留出实验本身不会生成被隐藏的 RAW。原始日影像则从海南 2024 年的 Sentinel-1 数据中取 8 月 12 日这一景。

## 复现同条件的云端 PyTorch 对照

云端用同一套权重、相同的目标日期掩码、相同的上下文、64 × 64 分块、重叠 16、Batch 1 和相同的后处理。若云端成图把当天的观测信息加回了结果，应另行展示常规成图，避免和板端留出结果混算。

1. 给云端浮点格式、设备、权重和输入版本留记录。保留板端 FP32 对照及 1 月测速表。
2. 将下面命令中的四个文件路径换成对应的 GeoTIFF。`--torch-precision` 填云端实际精度。源文件和预测必须按 VV、VH 顺序排列。
3. 在新目录中检查图、差异图和 `comparison.json`，然后更新首页的图注和表格。此时中列才标作“云端 PyTorch”。

```bash
python render_comparison.py \
  --date 2024-08-10 --region 海南 \
  --original /data/S1_daily_Hainan2024_2024-08-12.tif --observed-date 2024-08-12 \
  --sar /data/august_observation_RAW.tif \
  --torch /data/cloud_pytorch_GAN.tif --torch-location cloud --torch-precision FP32 \
  --trt /data/jetson_tensorrt_GAN.tif --out cloud-august
```

制图工具使用 Python、NumPy、Rasterio、Matplotlib 和微软雅黑或 Noto Sans CJK 中文字体。它检查两个波段、坐标系、仿射变换、尺寸、像素有效性与产品取值范围。权重、掩码、日期和后处理需结合双方运行记录核对，单靠 TIFF 无法判断。

| 文件 | 用途 |
| --- | --- |
| `original-b1.png`、`original-b2.png` | 原始日影像、PyTorch、Jetson TensorRT，附相同位置放大图 |
| `comparison-b1.png`、`comparison-b2.png` | 左栏改为项目尺度的观测参考 |
| `difference.png`、`comparison.json` | 两种模型输出的像素绝对差图和双波段统计 |

