#include "recognition.h"

// CTCDecoder
CTCDecoder::CTCDecoder() {
    character = {
            "blank", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "<", "=", ">", "?",
            "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O",
            "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "\\", "]", "^", "_",
            "`", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p",
            "q", "r", "s", "t", "u", "v", "w", "x", "y", "z", "{", "|", "}", "~", "!", "\"", "#",
            "$", "%", "&", "'", "(", ")", "*", "+", ",", "-", ".", "/", " ", " "
        };
}

std::pair<std::vector<std::string>, std::vector<std::vector<float>>>
    CTCDecoder::Decode(const std::vector<std::vector<int>>& indices, float* outputs, 
           int batch_size, int seq_len, int num_classes) {
        std::vector<std::string> results;
        std::vector<std::vector<float>> confidences;
        std::vector<int> ignored_tokens = {0}; // CTC blank

        for (int i = 0; i < batch_size; ++i) {
            std::vector<bool> selection(seq_len, true);
            
            // Remove consecutive duplicates
            for (int j = 1; j < seq_len; ++j) {
                if (indices[i][j] == indices[i][j - 1]) {
                    selection[j] = false;
                }
            }
            
            // Remove ignored tokens (blank)
            for (int j = 0; j < seq_len; ++j) {
                for (int ignored_token : ignored_tokens) {
                    if (indices[i][j] == ignored_token) {
                        selection[j] = false;
                        break;
                    }
                }
            }
            
            // Build result string and confidence
            std::string result;
            std::vector<float> confidence;
            
            for (int j = 0; j < seq_len; ++j) {
                if (selection[j]) {
                    int char_idx = indices[i][j];
                    result += character[char_idx];
                    
                    float conf = outputs[i * seq_len * num_classes + j * num_classes + char_idx];
                    confidence.push_back(conf);
                }
            }
            
            results.push_back(result);
            confidences.push_back(confidence);
        }

        return {results, confidences};
    }

std::pair<std::vector<std::string>, std::vector<std::vector<float>>>
    CTCDecoder::Run(float* outputs, const std::vector<int64_t>& output_shape) {
        // output_shape is [batch_size, sequence_length, num_classes]
        int batch_size = output_shape[0];
        int seq_len = output_shape[1];
        int num_classes = output_shape[2];

        std::vector<std::vector<int>> indices(batch_size, std::vector<int>(seq_len));
        
        // Get argmax for each position
        for (int b = 0; b < batch_size; ++b) {
            for (int s = 0; s < seq_len; ++s) {
                int max_idx = 0;
                float max_val = outputs[b * seq_len * num_classes + s * num_classes];
                
                for (int c = 1; c < num_classes; ++c) {
                    float val = outputs[b * seq_len * num_classes + s * num_classes + c];
                    if (val > max_val) {
                        max_val = val;
                        max_idx = c;
                    }
                }
                indices[b][s] = max_idx;
            }
        }
        return Decode(indices, outputs, batch_size, seq_len, num_classes);
    }

// Actual recognizer
Recognition::Recognition(std::string onnx_path, std::string model_name, int num_threads) {
    env = std::make_shared<Ort::Env>(
                ORT_LOGGING_LEVEL_WARNING, model_name.c_str()
            );

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(num_threads);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    session = std::make_shared<Ort::Session>(
        *env, onnx_path.c_str(), session_options
    );

    std::cout << "\033[1;32m" << "[INFO] Recognition model loaded" << "\033[0m" << std::endl;
}

cv::Mat Recognition::resize(const cv::Mat& image, float max_wh_ratio) {
    int input_h = input_shape[1];
    int input_w = input_shape[2];
        
    int h = image.rows;
    int w = image.cols;
        
    int calc_input_w = static_cast<int>(input_h * max_wh_ratio);
        
    // Get dynamic width from ONNX model if available
    auto input_shape_info = session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape_info.size() >= 4 && input_shape_info[3] > 0) {
        input_w = input_shape_info[3];
    } else {
        input_w = calc_input_w;
    }
        
    float ratio = static_cast<float>(w) / h;
    int resized_w;
        
    if (std::ceil(input_h * ratio) > input_w) {
        resized_w = input_w;
    } else {
        resized_w = static_cast<int>(std::ceil(input_h * ratio));
    }
    
    cv::Mat resized_image;
    cv::resize(image, resized_image, cv::Size(resized_w, input_h));
        
    // Convert to float and normalize
    resized_image.convertTo(resized_image, CV_32FC3, 1.0 / 255.0);
    resized_image = (resized_image - 0.5) / 0.5;
        
    // Transpose to CHW format
    std::vector<cv::Mat> channels(3);
    cv::split(resized_image, channels);
        
    // Swap B and R for RGB
    std::swap(channels[0], channels[2]);
        
    // Create padded image
    cv::Mat padded_image = cv::Mat::zeros(input_shape[0] * input_h, input_w, CV_32FC1);
        
    for (int i = 0; i < input_shape[0]; ++i) {
        channels[i].copyTo(padded_image(cv::Rect(0, i * input_h, resized_w, input_h)));
    }
        
    return padded_image;
}

std::pair<std::vector<std::string>, std::vector<std::vector<float>>>
    Recognition::Recognize(std::vector<cv::Mat>& images) {
    int batch_size = 6;
    int num_images = images.size();
        
    std::vector<std::string> results(num_images);
    std::vector<std::vector<float>> confidences(num_images);
    
    // Calculate aspect ratios and sort indices
    std::vector<int> indices(num_images);
    std::iota(indices.begin(), indices.end(), 0);
    
    std::sort(indices.begin(), indices.end(), [&images](int i1, int i2) {
        float ratio1 = static_cast<float>(images[i1].cols) / images[i1].rows;
        float ratio2 = static_cast<float>(images[i2].cols) / images[i2].rows;
        return ratio1 < ratio2;
    });
    
    for (int index = 0; index < num_images; index += batch_size) {
        int input_h = input_shape[1];
        int input_w = input_shape[2];
        float max_wh_ratio = static_cast<float>(input_w) / input_h;
        
        int current_batch_size = std::min(batch_size, num_images - index);
        
        // Calculate max width-height ratio for this batch
        for (int i = index; i < index + current_batch_size; ++i) {
            int h = images[indices[i]].rows;
            int w = images[indices[i]].cols;
            max_wh_ratio = std::max(max_wh_ratio, static_cast<float>(w) / h);
        }
        
        // Resize and prepare batch
        std::vector<float> batch_data;
        int actual_input_w = static_cast<int>(input_h * max_wh_ratio);
        
        for (int i = index; i < index + current_batch_size; ++i) {
            cv::Mat norm_image = resize(images[indices[i]], max_wh_ratio);
            actual_input_w = norm_image.cols; // Update with actual width
            
            float* ptr = norm_image.ptr<float>();
            int data_size = input_shape[0] * input_h * actual_input_w;
            batch_data.insert(batch_data.end(), ptr, ptr + data_size);
        }
        
        // Create input tensor
        std::vector<int64_t> input_dims = {
            current_batch_size, 
            input_shape[0], 
            input_h, 
            actual_input_w
        };
        
        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info,
            batch_data.data(),
            batch_data.size(),
            input_dims.data(),
            input_dims.size()
        );
        
        // Run inference
        auto output_tensors = session->Run(
            Ort::RunOptions{nullptr},
            input_names.data(),
            &input_tensor,
            1,
            output_names.data(),
            1
        );
        
        // Process outputs
        float* output_data = output_tensors[0].GetTensorMutableData<float>();
        auto output_shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
        
        auto [result, confidence] = ctc_decoder.Run(output_data, output_shape);
        
        for (int i = 0; i < result.size(); ++i) {
            results[indices[index + i]] = result[i];
            confidences[indices[index + i]] = confidence[i];
        }
    }
    
    std::cout << "recognize success" << std::endl;

    return {results, confidences};
}