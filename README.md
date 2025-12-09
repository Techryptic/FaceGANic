# FaceGANic Live (Real-Time GPU-Accelerated Face Swapping)

A real-time, GPU-optimized face-swapping web application built with **Flask**, **Socket.IO**, and a high-throughput inference pipeline. The system streams video frames to a backend that performs on-device facial landmark detection, alignment, and neural face-replacement in real time. It’s engineered for seamless deployment on cloud GPU platforms such as **TensorDock** or **RunPod**, requiring zero manual configuration—fully plug-and-play.

![](demo.gif)
> Source (2024): [@tech](https://twitter.com/tech/status/1841969713645289587)

### Model Availability Note

This project currently uses `inswapper_128.onnx`, which operates within a 128×128 aligned facial inputs. Higher-resolution variants such as the `inswapper-512-live` models have been demonstrated in research, but the model weights have not been publicly released. Several organizations in the face-swapping space are shifting toward closed, monetized service models rather than open distribution of inference weights.

Despite its lower input resolution, `inswapper_128.onnx` remains highly effective for practical use cases such as Teams or Zoom video calls. These platforms downscale and compress video streams significantly, meaning the perceptual difference between a 128×128 and higher-resolution face embedding is largely indistinguishable after transport encoding. In bandwidth-constrained or real-time collaboration scenarios, the model’s resolution becomes a non-limiting factor compared to codec artifacts and platform-level downsampling.

## Recommended Compute Targets

- **NVIDIA RTX 5090** — Cost-efficient real-time inference (≈ **$0.50/hr**).  
- **NVIDIA SXM5-class GPUs** — ~**25% higher throughput** for latency-critical workloads (≈ **$1.50/hr**).

## Key Features

- **Low-latency bidirectional streaming** via Socket.IO  
- **High frame-rate neural inference** leveraging TensorRT/ONNX Runtime GPU backends  
- **Accurate face tracking and alignment** using InsightFace models  
- **Neural face restoration & blending** for high visual fidelity  
- **Cloud-native architecture**, deployable on any GPU instance with minimal setup  
- **Automatic model fetching** on first run  

This stack provides a scalable, production-ready foundation for high-performance face-swapping applications.

## One-Time Environment Setup (Ubuntu 22.04 — TensorDock / RunPod / Any Cloud GPU)

The following notes describe the environment FaceGANic Live is designed for.  

### Base GPU Environment

Use an Ubuntu 22.04 image with an NVIDIA 550+ driver and CUDA 11.8.

Recommended container bases:

- `runpod/pytorch:2.0.1-py3.10-cuda11.8.0-devel-ubuntu22.04`
- `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04`

After this one-time environment prep, you can simply:

1. Clone or download this repository.

2. Run the installation script:
   ```
   ./run-installation.sh
   ```

   This script will install dependencies and set up the environment.

3. Download the required models:
   - The application will automatically download `inswapper_128.onnx` and `GFPGANv1.4.pth` on first run.
   - Place them in a `models/` directory at the project root.

## Usage

1. Run the server:
   ```
   python web_server.py
   ```

2. Open a web browser and navigate to `http://localhost:8889`.

3. Allow camera access and upload a source face image.

4. The application will swap faces in real-time from your webcam feed.


## Acknowledgments

This project builds upon and extends the excellent work of the [DeepLiveCam](https://github.com/hacksider/DeepLiveCam) project.  
FaceGANic Live adapts their face-swapping pipeline into a browser-accessible, GPU-accelerated web service with real-time streaming.  
Special thanks to the original developers for their foundational contributions to neural face-swapping research and open-source innovation, and another special thanks to the [Deep Insight](https://github.com/hacksider/deepinsight) team!