#ifndef DETECTION_H
#define DETECTION_H

#include <vector>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

class Detection {
    private:
        // onnx
        std::shared_ptr<Ort::Env> env; 
        std::shared_ptr<Ort::Session> session; 
        const std::vector<const char*> inputNames = {"x"};
        const std::vector<const char*> outputNames = {"fetch_name_0"};

        // params
        int min_size = 3;
        int max_size = 960;
        float box_thresh = 0.8f;
        float mask_thresh = 0.8f;

        cv::Mat mean; 
        cv::Mat std;   

        // method 
        cv::Mat zero_pad(const cv::Mat& frame);
        cv::Mat resize_with_limit(const cv::Mat& image);
        std::vector<float> prepareCHW(const cv::Mat& img);
        cv::Mat onnxInfer(std::vector<float> input, int h, int w); 
        std::pair<std::vector<std::vector<cv::Point>>, std::vector<float>> 
            boxes_from_bitmap(
                const cv::Mat& output, 
                const cv::Mat& mask, 
                int dest_width, 
                int dest_height
            );
        std::pair<std::vector<cv::Point2f>, float> get_min_boxes(const std::vector<cv::Point>& contour);
        float box_score(const cv::Mat& bitmap, const std::vector<cv::Point>& contour);
        std::vector<std::vector<cv::Point2f>> filter_polygon(
            const std::vector<std::vector<cv::Point>>& points, 
            int height, 
            int width
        );
        cv::Mat clip(cv::Mat points, int h, int w);
        cv::Mat clockwise_order(const cv::Mat& point);
        cv::Mat crop_image(const cv::Mat& image, const std::vector<cv::Point2f>& points);
        std::vector<cv::Point2f> sort_corners(const std::vector<cv::Point2f>& pts);
        
    public:
        Detection(std::string onnx_path, std::string model_name, int num_threads);
        std::vector<cv::Mat> Detect(cv::Mat frame);
};



#endif // DETECTION_H