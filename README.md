# Post-Training Static INT8 Calibration for Edge NPU Deployment

Comparing **FP32**, **Dynamic INT8**, and **Calibrated Static INT8 (QDQ format)** quantization on a Wireless RF Modulation Classifier (`BPSK`, `QPSK`, `16-QAM`, `64-QAM`) using ONNX Runtime and a 200-frame I/Q signal calibration dataset.

## How to Run
    pip install -r requirements.txt
    python calibrate_npu.py
