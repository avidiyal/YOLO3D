# YOLO3D with OpenVINO

Convert the YOLO3D models to OpenVINO IR once, then run them on an Intel CPU, GPU, or NPU. For a guided walkthrough, see the [blog post](3d-object-detection-openvino-blog.md).

## Setup and Inference Steps

All commands after step 1 are run from the `YOLO3D` directory.

### 1. Clone the repository and create a virtual environment

```bash
git clone https://github.com/avidiyal/YOLO3D.git
cd YOLO3D
python3 -m venv ov-yolo3d-env          # Windows: python -m venv ov-yolo3d-env
source ov-yolo3d-env/bin/activate      # Windows: ov-yolo3d-env\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements-cpu.txt
```

For Intel GPU and NPU devices, make sure to [install appropriate device drivers](https://docs.openvino.ai/2026/get-started/install-openvino/configurations.html).

### 3. Download model weights

This step downloads pre-trained model weights using the `get_weights.py` script. It saves `resnet18.pkl` and `yolov5s.pt` into the `weights/` directory.

```bash
python weights/get_weights.py
```

### 4. Convert Source Models to OpenVINO IR

This step uses `weights/convert_models.py` to convert the PyTorch YOLO `.pt` and ResNet `.pkl` checkpoints directly into OpenVINO IR (`.xml` and `.bin` files). Converted models are saved to `weights/openvino/` by default. To convert the default `yolov5s.pt` (using `models/yolov5s.yaml`) and `resnet18.pkl`, run:

```bash
python weights/convert_models.py
```

### 5. Quantize models to INT8 (optional)

This step uses NNCF (Neural Network Compression Framework) to post-training quantize the OpenVINO IR models produced in step 4 down to INT8, which can speed up inference at a small accuracy cost. NNCF is installed with `requirements-cpu.txt`.

- **Quantize YOLOv5s** (`weights/quantize_yolo.py`), using real calibration images from `eval/image_2/`:

  ```bash
  python weights/quantize_yolo.py --ir weights/openvino/yolov5s.xml --images eval/image_2/ --output weights/openvino/yolov5s_int8.xml
  ```

  This writes `yolov5s_int8.xml` / `yolov5s_int8.bin` to `weights/openvino/`. For demo purposes, this calibrates on only the few sample images in `eval/image_2/`. For a real model, use a full, representative dataset for calibration.

- **Quantize ResNet18 regressor** (`weights/quantize_resnet.py`) with real labeled KITTI object crops streamed from Hugging Face. It reads `weights/openvino/resnet18.xml` and writes `weights/openvino/resnet18_int8.xml` by default:

  ```bash
  python weights/quantize_resnet.py
  ```

  The crop preprocessing matches ResNet evaluation. By default calibration uses up to 300 crops from the final contiguous shard of approximately 1,000 training images, while `accuracy.py` evaluates the first 1,000 streamed images, keeping the two samples separate. Use `--max-samples`, `--tail-images`, `--hf-dataset`, `--hf-split`, `--ir`, and `--output` to change the number of crops, the partition, data source, or model paths.

For details on benchmarking these quantized models, see the [Benchmarking Guide](README_benchmarking.md#benchmarking-int8-quantized-models).

### 6. Run inference scripts

- **Original PyTorch inference script.** It saves the annotated images to `output_pytorch/`:

  ```bash
  python inference.py --save_result --output_path output_pytorch
  ```

- **OpenVINO inference script.** It runs the YOLO and ResNet IR models from step 4 with OpenVINO and saves the annotated images to `output_cpu/`:

  ```bash
  python inference_scripts/inference_openvino_xml.py --save_result --output_path output_cpu
  ```

  Choose the OpenVINO device with `--device` (`CPU`, `GPU`, or `NPU`; default `CPU`). To place the two models on different devices, use `--det_device` for YOLO and `--reg_device` for the regressor:

  ```bash
  python inference_scripts/inference_openvino_xml.py --device NPU --save_result --output_path output_npu
  python inference_scripts/inference_openvino_xml.py --det_device GPU --reg_device NPU --save_result --output_path output_split
  ```

  To check that the INT8 models from step 5 produce correct 3D detections, point `--weights`/`--reg_weights` at the quantized files:

  ```bash
  python inference_scripts/inference_openvino_xml.py --weights weights/openvino/yolov5s_int8.xml --reg_weights weights/openvino/resnet18_int8.xml --save_result --output_path output_int8
  ```

### 7. Measure source and OpenVINO accuracy

`accuracy.py` evaluates either model type alone or prints comparable results for both models. It is tested with local KITTI data and the Hugging Face `nateraw/kitti` dataset. Other datasets need an adapter that maps their images, boxes, class names, and (for ResNet) orientation/dimensions into the KITTI fields this evaluator expects. Changing only the dataset ID or column names is not enough unless the annotation schema is compatible.

By default, it evaluates at most 1,000 images. Use a local labeled KITTI split with this layout:

```text
<dataset>/image_2/000001.png
<dataset>/label_2/000001.txt
```

YOLO reports 2D detection precision, recall, mAP@0.5, and mAP@0.5:0.95. The supplied COCO model is evaluated only on matching KITTI `Car` and `Pedestrian` classes. ResNet uses ground-truth 2D boxes to crop objects, isolating 3D regression quality from YOLO. It reports orientation and height/width/length errors; classes without learned average dimensions are skipped. These are task-specific comparison metrics, not one universal accuracy score.

```bash
# Compare source YOLOv5 with its OpenVINO IR on CPU.
python inference_scripts/accuracy.py yolo --source-model weights/yolov5s.pt --openvino-model weights/openvino/yolov5s.xml --dataset /path/to/KITTI/training --device CPU

# Evaluate the source ResNet and OpenVINO ResNet on an NPU.
python inference_scripts/accuracy.py resnet --source-model weights/resnet18.pkl --openvino-model weights/openvino/resnet18.xml --dataset /path/to/KITTI/training --device NPU
```

To stream a labeled 1,000-image sample without downloading the entire corpus, use the Hugging Face KITTI training split:

```bash
python inference_scripts/accuracy.py yolo --source-model weights/yolov5s.pt --openvino-model weights/openvino/yolov5s.xml --hf-dataset nateraw/kitti --device CPU
```

This uses labeled training images because the official KITTI test annotations are not public. Pass `--limit 0` to evaluate every streamed image, or `--limit 100` for a faster smoke test. Hugging Face data streams in source order by default to keep memory usage bounded; `--shuffle-seed 42` opts into reproducible shuffled sampling when sufficient memory is available. Pass only `--source-model` or only `--openvino-model` to evaluate one model. `--device` applies only to the OpenVINO model; PyTorch runs on CPU so the comparison focuses on model outputs rather than execution devices.

## Benchmarking Performance

For detailed instructions on how to run benchmarks, please refer to the [Benchmarking Guide](README_benchmarking.md).
