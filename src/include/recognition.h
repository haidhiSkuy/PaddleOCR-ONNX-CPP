#ifndef RECOGNITION_H
#define RECOGNITION_H

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <iostream>

class CTCDecoder {
private:
    std::vector<std::string> character;

    std::pair<std::vector<std::string>, std::vector<std::vector<float>>>
    Decode(const std::vector<std::vector<int>>& indices, float* outputs, 
           int batch_size, int seq_len, int num_classes);

public:
    CTCDecoder();

    std::pair<std::vector<std::string>, std::vector<std::vector<float>>>
    Run(float* outputs, const std::vector<int64_t>& output_shape);
};

class Recognition {
private:
    std::shared_ptr<Ort::Env> env; 
    std::shared_ptr<Ort::Session> session; 
    std::vector<const char*> input_names = {"x"};
    std::vector<const char*> output_names = {"fetch_name_0"};

    std::vector<int> input_shape = {3, 48, 320};
    CTCDecoder ctc_decoder;

public:
    Recognition(std::string onnx_path, std::string model_name, int num_threads);

    cv::Mat resize(const cv::Mat& image, float max_wh_ratio);

    std::pair<std::vector<std::string>, std::vector<std::vector<float>>>
        Recognize(std::vector<cv::Mat>& images);
};

#endif // RECOGNITION_H