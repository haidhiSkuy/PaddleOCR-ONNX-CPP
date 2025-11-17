#ifndef CLASSIFICATION_H
#define CLASSIFICATION_H

#include <memory>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

class Classification {
    private:
        // onnx
        std::shared_ptr<Ort::Env> env; 
        std::shared_ptr<Ort::Session> session; 
        const std::vector<const char*> input_names = {"x"};
        const std::vector<const char*> output_names = {"fetch_name_0"};

        // params 
        float threshold = 0.98;
        const std::vector<const char*> labels = {"0", "180"};
        static constexpr int INPUT_C = 3;
        static constexpr int INPUT_H = 48;
        static constexpr int INPUT_W = 192;

        // method
        cv::Mat Resize(const cv::Mat& image); 

    public:
        Classification(std::string onnx_path, std::string model_name, int num_threads);
        std::pair<std::vector<cv::Mat>, std::vector<std::pair<std::string, float>>> 
            Classify(std::vector<cv::Mat>& images);

};

#endif // CLASSIFICATION_H