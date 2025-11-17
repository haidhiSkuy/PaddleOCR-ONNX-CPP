# PaddleOCR ONNX CPP
How to infer PaddleOCR using ONNX C++ 

```bash
mkdir build && cd build
cmake -G Ninja ..
ninja -j $(nproc)
./onnx_cpp
```

thanks to https://github.com/jahongir7174/PaddleOCR-onnx for the reference
