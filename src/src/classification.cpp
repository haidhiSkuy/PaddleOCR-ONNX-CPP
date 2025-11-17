#include "classification.h"
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <clipper.hpp>
#include <cmath>
#include <algorithm>
#include <numeric>

Classification::Classification(std::string onnx_path, std::string model_name, int num_threads) {
    env = std::make_shared<Ort::Env>(
                ORT_LOGGING_LEVEL_WARNING, model_name.c_str()
            );

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(num_threads);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    session = std::make_shared<Ort::Session>(
        *env, onnx_path.c_str(), session_options
    );

    std::cout << "\033[1;32m" << "[INFO] Classification model loaded" << "\033[0m" << std::endl;
}

cv::Mat Classification::Resize(const cv::Mat& image) {
    int h = image.rows;
        int w = image.cols;
        float ratio = static_cast<float>(w) / h;
        
        int resized_w;
        if (std::ceil(INPUT_H * ratio) > INPUT_W) {
            resized_w = INPUT_W;
        } else {
            resized_w = static_cast<int>(std::ceil(INPUT_H * ratio));
        }
        
        cv::Mat resized_image;
        cv::resize(image, resized_image, cv::Size(resized_w, INPUT_H));
        
        // Convert to float and normalize
        resized_image.convertTo(resized_image, CV_32FC3, 1.0 / 255.0);
        resized_image = (resized_image - 0.5) / 0.5;
        
        // Create padded image with CHW layout
        cv::Mat padded_image = cv::Mat::zeros(INPUT_H, INPUT_W, CV_32FC3);
        resized_image.copyTo(padded_image(cv::Rect(0, 0, resized_w, INPUT_H)));
        
        // Convert BGR to RGB and HWC to CHW
        std::vector<cv::Mat> channels(3);
        cv::split(padded_image, channels);
        
        // Swap B and R for RGB
        std::swap(channels[0], channels[2]);
        
        // Create CHW layout
        cv::Mat chw_image(INPUT_C * INPUT_H, INPUT_W, CV_32FC1);
        for (int i = 0; i < INPUT_C; ++i) {
            channels[i].copyTo(chw_image(cv::Rect(0, i * INPUT_H, INPUT_W, INPUT_H)));
        }
        
        return chw_image;
}

std::pair<std::vector<cv::Mat>, std::vector<std::pair<std::string, float>>> Classification::Classify(std::vector<cv::Mat>& images) {
    int num_images = images.size();
    std::vector<std::pair<std::string, float>> results(num_images, {"", 0.0f});
        
        // Calculate aspect ratios and sort indices
        std::vector<int> indices(num_images);
        std::iota(indices.begin(), indices.end(), 0);
        
        std::sort(indices.begin(), indices.end(), [&images](int i1, int i2) {
            float ratio1 = static_cast<float>(images[i1].cols) / images[i1].rows;
            float ratio2 = static_cast<float>(images[i2].cols) / images[i2].rows;
            return ratio1 < ratio2;
        });

        int batch_size = 6;
        
        for (int i = 0; i < num_images; i += batch_size) {            
            int current_batch_size = std::min(batch_size, num_images - i);
            std::vector<float> batch_data;
            batch_data.reserve(current_batch_size * INPUT_C * INPUT_H * INPUT_W);
            
            // Prepare batch
            for (int j = 0; j < current_batch_size; ++j) {
                cv::Mat norm_img = Resize(images[indices[i + j]]);
                float* ptr = norm_img.ptr<float>();
                batch_data.insert(batch_data.end(), ptr, ptr + INPUT_C * INPUT_H * INPUT_W);
            }
            
            std::vector<int64_t> input_shape = {current_batch_size, INPUT_C, INPUT_H, INPUT_W};
            
            auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info, 
                batch_data.data(), 
                batch_data.size(),
                input_shape.data(), 
                input_shape.size()
            );
            
            auto output_tensors = session->Run(
                Ort::RunOptions{nullptr},
                input_names.data(),
                &input_tensor,
                1,
                output_names.data(),
                1
            );
            
            float* output_data = output_tensors[0].GetTensorMutableData<float>();
            auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
            int num_classes = output_shape[1];
            
            for (int j = 0; j < current_batch_size; ++j) {
                int max_idx = 0;
                float max_val = output_data[j * num_classes];
                
                for (int k = 1; k < num_classes; ++k) {
                    if (output_data[j * num_classes + k] > max_val) {
                        max_val = output_data[j * num_classes + k];
                        max_idx = k;
                    }
                }
                
                std::string label = labels[max_idx];
                float score = max_val;

                results[indices[i + j]] = {label, score};
                
                if (label == "180" && score > threshold) {
                    cv::rotate(images[indices[i + j]], images[indices[i + j]], cv::ROTATE_180);
                }
            }
        }

        return {images, results};
}