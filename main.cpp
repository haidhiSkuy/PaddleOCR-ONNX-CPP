#include <iostream>
#include <string>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include "detection.h"
#include "classification.h"
#include "recognition.h"

int main() {
    Detection detector = Detection("/workspaces/onnx-cpp/models/detection.onnx","Detection", 1);
    Classification classifier = Classification("/workspaces/onnx-cpp/models/classification.onnx", "Classification", 1);
    Recognition recognizer = Recognition("/workspaces/onnx-cpp/models/recognition.onnx", "Recognition", 1);
    
    // read image
    cv::Mat frame = cv::imread("/workspaces/onnx-cpp/image2.png"); 
    
    std::vector<cv::Mat> detection_results = detector.Detect(frame);
    auto [cropped_images, angles] = classifier.Classify(detection_results);
    auto [results, confidences] = recognizer.Recognize(cropped_images); 

    for(int i = results.size() - 1; i >= 0; i--) {
        std::cout << results[i] << std::endl;
    }


    return 0;

}