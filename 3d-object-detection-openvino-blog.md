# YOLO3D with OpenVINO: Convert Once, Run on CPU, GPU, or NPU

Say you're adding a vision feature to a desktop application. By the time your code starts, a local large language model (LLM) may already be using the GPU, and a video call may be keeping the neural processing unit (NPU) busy with background blur. So where does your model run? With [OpenVINO™](https://docs.openvino.ai/), you don't have to decide up front.

You convert the model once, and the device it runs on is just a string you pass when you load it. To show what that looks like in practice, we took [YOLO3D](https://github.com/ruhyadi/YOLO3D), a small 3D object detection pipeline built from two neural networks, and ran it on the CPU, GPU, and NPU of an Intel® Core™ Ultra AI PC without changing the code. You don't need that exact machine to follow along. The same steps work on any Intel CPU, GPU, or NPU that [OpenVINO supports](https://docs.openvino.ai/2026/about-openvino/release-notes-openvino/system-requirements.html).

3D perception is moving into robotics and other real-world systems, and there it matters that models run reliably on whatever hardware the system has. OpenVINO's Intermediate Representation (IR) format and device flexibility help with exactly that.

**What you'll see:**

- A single set of OpenVINO model files runs on the CPU, the GPU, and the NPU.
- The target device is selected with one argument, and the two models in the pipeline can be assigned to different devices.
- On an Intel Core Ultra processor (Series 2) AI PC, the full pipeline ran in real time on both the GPU and the NPU. The CPU also runs the pipeline and is always available as a fallback.¹
- Optional post-training quantization to 8-bit integers (INT8) can increase inference speed. Each model is quantized by running one script, and no retraining is required.

## YOLO3D Pipeline Architecture:

YOLO3D consists of two small neural networks connected by conventional code, a structure common to many vision applications:

1. **Detection.** YOLOv5s detects the objects and returns a 2D bounding box for each one.
2. **Regression.** A ResNet18-based regressor processes each object crop. It predicts the orientation of the object and the difference between its dimensions and the class average.
3. **Geometry.** The code combines these predictions with the camera calibration to compute the 3D bounding boxes, then draws them on the image.

![Projected YOLO3D bounding boxes in a KITTI driving scene](https://raw.githubusercontent.com/avidiyal/YOLO3D/main/runs_xml/000.png)

*Output of the OpenVINO pipeline on a scene from the [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/). The boxes are estimates from a single image, not depth measurements.*

The two-model structure makes the pipeline a suitable example, because the models are later assigned to different devices. None of the steps below is specific to YOLO3D, and the same procedure applies to other models.

## Step by Step: Conversion, Quantization, and Inference

Requirements:

- An Intel CPU, Git, and Python 3 (version 3.12 was used here).
- For an Intel GPU or NPU, the [device drivers](https://docs.openvino.ai/2026/get-started/install-openvino/configurations.html), so that OpenVINO can use the device.

An Intel Core Ultra AI PC provides all three devices.

Conventions:

- All commands after step 1 are run from the `YOLO3D` directory.
- The commands are written for Linux. Step 1 is the only step that differs on Windows, and the Windows alternatives are given in its comments.
- Every other command is a single line that works in Command Prompt and PowerShell.

**1. Clone the repository and install the dependencies.**

```bash
git clone https://github.com/avidiyal/YOLO3D.git
cd YOLO3D
python3 -m venv ov-yolo3d-env          # Windows: python -m venv ov-yolo3d-env
source ov-yolo3d-env/bin/activate      # Windows: ov-yolo3d-env\Scripts\activate
pip install -r requirements-cpu.txt
```

**2. Download the PyTorch checkpoints and convert them to OpenVINO.**

This step is required only once.

```bash
python weights/get_weights.py
python weights/convert_models.py
```

Output:

```text
weights/openvino/
├── yolov5s.xml
├── yolov5s.bin
├── resnet18.xml
└── resnet18.bin
```

**3. Optional: quantize the models to INT8.**

```bash
python weights/quantize_yolo.py --ir weights/openvino/yolov5s.xml --images eval/image_2/ --output weights/openvino/yolov5s_int8.xml

python weights/quantize_resnet.py
```

- Quantization converts the weights and activations of a model from floating point to 8-bit integers (INT8). This can increase inference speed with minimal accuracy loss.
- [NNCF](https://github.com/openvinotoolkit/nncf) performs the quantization. The two scripts run in about one minute in total, and no retraining is required.
- To keep the example short, the YOLO command calibrates on only the few sample images in `eval/image_2`. Calibrate a real model on a full, representative dataset.
- The ResNet script streams labeled KITTI images from Hugging Face for calibration and therefore requires an internet connection. This data is required for quantization only, not for inference.
- The INT8 models are written next to the originals as `yolov5s_int8.xml` and `resnet18_int8.xml`, and they run on every device. Steps 5 and 7 use them.

**4. List the devices available to OpenVINO.**

```bash
python -c "import openvino as ov; print(ov.Core().available_devices)"
```

Example output on a system with all three devices:

```text
['CPU', 'GPU', 'NPU']
```

- Device names must be used exactly as printed.
- On a system with more than one GPU, the devices are listed as `GPU.0`, `GPU.1`, and so on.

**5. Run the 3D pipeline on each device.**

`inference_openvino_xml.py` is a short demonstration script that runs the YOLO3D pipeline with OpenVINO. Its default input is the set of images in `eval/image_2`. To list all options:

```bash
python inference_scripts/inference_openvino_xml.py --help
```

One run per device:

```bash
python inference_scripts/inference_openvino_xml.py --device CPU --save_result --output_path output_cpu

python inference_scripts/inference_openvino_xml.py --device GPU --save_result --output_path output_gpu

python inference_scripts/inference_openvino_xml.py --device NPU --save_result --output_path output_npu
```

- Apart from the output directory, `--device` is the only argument that differs between the commands.
- Each run logs the device on which the models execute and saves the annotated images to its output directory.
- The output directories show the same objects detected on every device.

To run the quantized models from step 3, pass the INT8 model paths. Any device can be used:

```bash
python inference_scripts/inference_openvino_xml.py --device NPU --weights weights/openvino/yolov5s_int8.xml --reg_weights weights/openvino/resnet18_int8.xml --save_result --output_path output_npu_int8
```

**6. Split the pipeline across two devices.**

```bash
python inference_scripts/inference_openvino_xml.py --det_device GPU --reg_device NPU --save_result --output_path output_split
```

- `--det_device` places the detector on the GPU, and `--reg_device` places the 3D regressor on the NPU.
- Any two devices listed in step 4 can be combined.

**7. Benchmark the pipeline on the target hardware.**

`benchmark_full_pipeline.py` reports the time spent in each stage and the overall frames per second. To compare devices, change the value of `--device`.

FP32 (32-bit floating-point) models:

```bash
python inference_scripts/benchmark_full_pipeline.py --pipeline_type ir_openvino --yolo_weights weights/openvino/yolov5s.xml --regressor_weights weights/openvino/resnet18.xml --dataset_path eval/image_2/ --calib_file eval/camera_cal/calib_cam_to_cam.txt --device NPU
```

INT8 models from step 3:

```bash
python inference_scripts/benchmark_full_pipeline.py --pipeline_type ir_openvino --yolo_weights weights/openvino/yolov5s_int8.xml --regressor_weights weights/openvino/resnet18_int8.xml --dataset_path eval/image_2/ --calib_file eval/camera_cal/calib_cam_to_cam.txt --device NPU
```

## Device Allocation

Because the same model files compile for any device, each part of the pipeline can be placed on a device with spare capacity and moved later without changes to the rest of the application. The following table gives examples:

| System state | Device for the 3D pipeline |
|---|---|
| The GPU is occupied by a local LLM, a game, or other graphics work | The NPU, or the NPU and CPU together |
| The NPU is occupied by video-call effects or other background AI | The GPU |
| The system is on battery for a long session | The NPU, which is designed for sustained, low-power AI |
| The CPU is occupied by a software build or a video export | The GPU or the NPU |

The detector and the regressor are separate models and therefore do not need to share a device. The following code implements the split from step 6. It is run from the `YOLO3D` directory:

```python
import openvino as ov

core = ov.Core()
core.set_property({"CACHE_DIR": "model_cache"})  # reuse compiled models on later runs

def load(path, shape, device):
    model = core.read_model(path)
    # static shapes work on every device, including the NPU
    model.reshape({model.input(0): shape})
    return core.compile_model(model, device)

detector = load("weights/openvino/yolov5s.xml", [1, 3, 640, 640], "GPU")
regressor = load("weights/openvino/resnet18.xml", [1, 3, 224, 224], "NPU")
print(detector.get_property("EXECUTION_DEVICES"))
print(regressor.get_property("EXECUTION_DEVICES"))
```

To move the regressor to the CPU, change the device argument:

```python
regressor = load("weights/openvino/resnet18.xml", [1, 3, 224, 224], "CPU")
```

Two further OpenVINO features support moving models between devices:

- **Model caching.** With `CACHE_DIR` set, OpenVINO saves each compiled model and reuses it on later runs, which reduces application startup time. See [model caching](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/optimizing-latency/model-caching-overview.html).
- **Automatic device selection.** With `"AUTO:NPU,GPU,CPU"` as the device name, OpenVINO selects the first available device in the list. See [automatic device selection](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/auto-device-selection.html).

## Conversion and Cross-Device Validation

Conversion:

- The [conversion script](https://github.com/avidiyal/YOLO3D/blob/main/weights/convert_models.py) calls [`ov.convert_model`](https://docs.openvino.ai/2026/openvino-workflow/model-preparation/convert-model-pytorch.html) on each PyTorch model.
- The `.xml` and `.bin` files that it writes are the only model files required, regardless of the device.
- For the regressor, the script uses the OpenVINO [preprocessing API](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/optimize-preprocessing.html) to move input conversion and normalization into the model. The preprocessing therefore also runs on the selected device.

Validation:

- Results are not bit-identical across devices. By default, the GPU and NPU typically compute in 16-bit floating point, and the CPU in 32-bit floating point.
- In our runs, every device detected the same objects, and the 3D boxes differed only slightly.

To quantify the difference, the [accuracy evaluator](https://github.com/avidiyal/YOLO3D/blob/main/inference_scripts/accuracy.py) compares the original PyTorch model with the OpenVINO model on labeled KITTI images:

```bash
python inference_scripts/accuracy.py resnet --source-model weights/resnet18.pkl --openvino-model weights/openvino/resnet18.xml --hf-dataset nateraw/kitti --limit 100 --device NPU
```

Run the same check on the INT8 models before relying on them. The [accuracy workflow](https://github.com/avidiyal/YOLO3D/blob/main/README_openvino.md#7-measure-source-and-openvino-accuracy) describes the procedure in detail.

## Conclusion

One conversion step and one API were sufficient to run YOLO3D on three devices, and moving a model between devices required changing one string. The device for a vision workload can therefore be chosen according to the other workloads on the system.

- [Follow the steps above](#step-by-step-conversion-quantization-and-inference) and measure the pipeline on the target hardware.
- Apply the same approach to other models. The [OpenVINO notebooks](https://github.com/openvinotoolkit/openvino_notebooks) provide examples to start from.
- The code, conversion scripts, and benchmark scripts are available in the [YOLO3D repository](https://github.com/avidiyal/YOLO3D).

---

## Notices and Credits

¹ Test configuration: Intel® Core™ Ultra 5 processor 236V with integrated Intel® Arc™ GPU and Intel® AI Boost NPU, 16 GB memory, Ubuntu 24.04, OpenVINO 2026.4.1, Intel NPU driver 1.38, Intel GPU compute runtime 26.40. The full pipeline was measured with `benchmark_full_pipeline.py` on the sample KITTI images in the repository, with the FP32 models. Real time means faster than the frame rate of the camera that recorded the KITTI driving data. Tested in November 2026. Performance varies by use, configuration and other factors. Learn more at [www.intel.com/PerformanceIndex](https://www.intel.com/PerformanceIndex).

- [YOLO3D](https://github.com/ruhyadi/YOLO3D) implementation by ruhyadi, based on *3D Bounding Box Estimation Using Deep Learning and Geometry* by [Mousavian et al.](https://arxiv.org/abs/1612.00496).
- [YOLOv5](https://github.com/ultralytics/yolov5) by Ultralytics, licensed under GPL-3.0.
- [OpenVINO™](https://github.com/openvinotoolkit/openvino) toolkit by Intel, licensed under Apache-2.0.
- Example image from the [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) by Geiger et al., licensed under CC BY-NC-SA 3.0.
- Intel, the Intel logo, and other Intel marks are trademarks of Intel Corporation or its subsidiaries. Other names and brands may be claimed as the property of others.
