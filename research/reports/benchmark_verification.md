# Second-Pass Benchmark Verification Report

All benchmarks below use identical model weights (`sign_model.h5`, 2,597,722 params, 12.849 MB), identical `300x300x3` float32 batch-size-1 inputs, and **100 measured iterations** after warm-up on Ubuntu 26.04.1 LTS (Intel Core i5-12450H, NVIDIA GeForce RTX 2050 4 GB VRAM, TensorFlow `2.22.0-rc0`).

## 1. Execution-Path Comparison (100 Measured Iterations, Batch=1)

| Device | Execution Path | Mean (ms) | Median (ms) | P95 (ms) | Std (ms) | Sustained FPS |
|---|---|---:|---:|---:|---:|---:|
| CPU (`CUDA_VISIBLE_DEVICES=""`) | `model.predict()` | 2195.08 | 2115.53 | 2470.18 | 333.33 | 0.46 |
| CPU (`CUDA_VISIBLE_DEVICES=""`) | Direct `model(x, training=False)` | 2105.41 | 2101.72 | 2149.40 | 27.71 | 0.47 |
| CPU (`CUDA_VISIBLE_DEVICES=""`) | `@tf.function` | 2078.01 | 2039.37 | 2318.25 | 102.28 | 0.48 |
| **CPU (`CUDA_VISIBLE_DEVICES=""`)** | **TFLite (XNNPACK Delegate)** | **11.30** | **11.20** | **11.94** | **0.38** | **88.51** |
| GPU (RTX 2050) | `model.predict()` | 47.69 | 47.03 | 50.67 | 3.84 | 20.97 |
| GPU (RTX 2050) | Direct `model(x, training=False)` | 47.79 | 47.69 | 49.41 | 0.97 | 20.92 |
| **GPU (RTX 2050)** | **`@tf.function` (XLA/cuDNN)** | **6.11** | **5.94** | **6.97** | **0.56** | **163.78** |

**Root Cause of ~314× CPU/GPU Gap:** The first-pass gap (2926.97 ms vs 9.33 ms) was caused by TensorFlow `2.22.0-rc0`'s standard CPU op-dispatch overhead on batch-1 depthwise-separable convolutions. Converting the exact same `sign_model.h5` to **TFLite with XNNPACK** reduces CPU latency from **2078.01 ms → 11.30 ms (183.9× speedup, 88.51 FPS)** without a GPU.

## 2. Separated End-to-End Pipeline Benchmark (100 Measured Iterations, RTX 2050)
Using [benchmark_pipeline.py](file:///home/prem/Prem%20Projects/ASL%20recognition/experiments/benchmark_pipeline.py) with a verified hand-detected sample (`Data/E/Image_1738250778.804561.jpg`, JPEG Q95):

| Pipeline Mode | Hand Detected | CNN Recognized | JPEG Decode | MediaPipe Detect | ROI + Landmark | CNN Infer | Decoder + JSON | Total E2E | Sustained FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Blank-Frame Rejection** | 0 / 100 | 0 / 100 | 0.43 ms | 9.53 ms | 0.00 ms | 0.00 ms | 0.02 ms | **10.01 ms** | **99.93 FPS** |
| **Successful Recognition** | 100 / 100 | 100 / 100 | 0.34 ms | 17.03 ms | 0.86 ms | 7.55 ms | 0.03 ms | **25.96 ms** | **38.53 FPS** |

