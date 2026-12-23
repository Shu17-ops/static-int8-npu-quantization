import os, time, numpy as np, torch, torch.nn as nn, onnxruntime as ort
from torch.utils.data import TensorDataset, DataLoader
from onnxruntime.quantization import quantize_dynamic, quantize_static, CalibrationDataReader, QuantType, QuantFormat

def generate_iq(n_samples=2000, seq_len=256, snr_db=10.0):
    X, y = [], []
    constellations = [
        np.array([-1+0j, 1+0j]),
        np.array([-1-1j, -1+1j, 1-1j, 1+1j]) / np.sqrt(2),
        np.array([i + 1j*q for i in [-3,-1,1,3] for q in [-3,-1,1,3]]) / np.sqrt(10),
        np.array([i + 1j*q for i in [-7,-5,-3,-1,1,3,5,7] for q in [-7,-5,-3,-1,1,3,5,7]]) / np.sqrt(42)
    ]
    for _ in range(n_samples):
        m = np.random.randint(0, 4)
        syms = np.random.choice(constellations[m], size=seq_len)
        noise = np.sqrt((10 ** (-snr_db / 10.0)) / 2) * (np.random.randn(seq_len) + 1j * np.random.randn(seq_len))
        rx = syms + noise
        X.append(np.stack([rx.real, rx.imag], axis=0))
        y.append(m)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)

class CumulantRFNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 4))
    def forward(self, x):
        I, Q = x[:, 0, :], x[:, 1, :]
        r2 = I**2 + Q**2
        m21 = r2.mean(dim=-1)
        m42 = (r2**2).mean(dim=-1)
        iq4 = ((I**4 + Q**4) / (m21.unsqueeze(-1)**2 + 1e-6)).mean(dim=-1)
        std_r = r2.std(dim=-1)
        return self.net(torch.stack([m21, m42, iq4, std_r], dim=1))

np.random.seed(42); torch.manual_seed(42)
train_X, train_y = generate_iq(4000, snr_db=10.0)
calib_X, _ = generate_iq(200, snr_db=10.0)
test_X, test_y = generate_iq(500, snr_db=10.0)

loader = DataLoader(TensorDataset(torch.tensor(train_X), torch.tensor(train_y)), batch_size=64, shuffle=True)
model = CumulantRFNet()
opt = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(15):
    for bx, by in loader:
        opt.zero_grad(); nn.CrossEntropyLoss()(model(bx), by).backward(); opt.step()

model.eval()
fp32_model, dyn_model, stat_model = "rf_fp32.onnx", "rf_dynamic_int8.onnx", "rf_static_int8.onnx"
torch.onnx.export(model, torch.randn(1, 2, 256), fp32_model, input_names=["iq_frame"], output_names=["logits"], dynamo=False)

class IQReader(CalibrationDataReader):
    def __init__(self, d): self.it = iter([{"iq_frame": d[i:i+1]} for i in range(len(d))])
    def get_next(self): return next(self.it, None)

quantize_dynamic(fp32_model, dyn_model, weight_type=QuantType.QUInt8)
quantize_static(fp32_model, stat_model, IQReader(calib_X), quant_format=QuantFormat.QDQ, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)

print("\n=== NPU QUANTIZATION BENCHMARK (FP32 vs DYNAMIC INT8 vs STATIC INT8) ===")
for name, path in [("FP32 Baseline", fp32_model), ("Dynamic INT8", dyn_model), ("Static INT8 (QDQ)", stat_model)]:
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    preds = [np.argmax(sess.run(None, {"iq_frame": test_X[i:i+1]})[0]) for i in range(len(test_X))]
    acc = np.mean(np.array(preds) == test_y) * 100
    t0 = time.perf_counter()
    for _ in range(1000): _ = sess.run(None, {"iq_frame": test_X[0:1]})
    lat_ms = ((time.perf_counter() - t0) / 1000) * 1000
    print(f"{name:18s} | Size: {os.path.getsize(path)/1024:5.2f} KB | Latency: {lat_ms:.3f} ms | +10dB Acc: {acc:5.1f}%")
