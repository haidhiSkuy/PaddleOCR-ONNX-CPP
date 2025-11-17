#include "detection.h"
#include <iostream>
#include <vector>
#include <opencv2/opencv.hpp>
#include <clipper.hpp>

Detection::Detection(std::string onnx_path, std::string model_name, int num_threads) {
    env = std::make_shared<Ort::Env>(
                ORT_LOGGING_LEVEL_WARNING, model_name.c_str()
            );

    Ort::SessionOptions sessionOptions;
    sessionOptions.SetIntraOpNumThreads(num_threads);
    sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

    session = std::make_shared<Ort::Session>(
        *env, onnx_path.c_str(), sessionOptions
    );

    mean = (cv::Mat_<double>(1, 3) << 123.675, 116.28, 103.53);
    std = (cv::Mat_<double>(1, 3) <<  58.395, 57.12, 57.375);
    cv::divide(1.0, std, std);

    std::cout << "\033[1;32m" << "[INFO] Detection model loaded" << "\033[0m" << std::endl;
}


cv::Mat Detection::clip(cv::Mat points, int h, int w) {
    for (int i = 0; i < points.rows; i++) {
        points.at<float>(i, 0) = std::min(std::max(points.at<float>(i, 0), 0.0f), static_cast<float>(w - 1));
        points.at<float>(i, 1) = std::min(std::max(points.at<float>(i, 1), 0.0f), static_cast<float>(h - 1));
    }
    return points;
}

cv::Mat Detection::clockwise_order(const cv::Mat& point) {
    cv::Mat poly = cv::Mat::zeros(4, 2, CV_32F);
    
    // Sum across columns
    std::vector<float> sums(4);
    for (int i = 0; i < 4; i++) {
        sums[i] = point.at<float>(i, 0) + point.at<float>(i, 1);
    }
    
    // Find min and max indices
    int min_idx = std::min_element(sums.begin(), sums.end()) - sums.begin();
    int max_idx = std::max_element(sums.begin(), sums.end()) - sums.begin();
    
    poly.at<float>(0, 0) = point.at<float>(min_idx, 0);
    poly.at<float>(0, 1) = point.at<float>(min_idx, 1);
    poly.at<float>(2, 0) = point.at<float>(max_idx, 0);
    poly.at<float>(2, 1) = point.at<float>(max_idx, 1);
    
    // Get remaining two points
    std::vector<cv::Point2f> tmp;
    for (int i = 0; i < 4; i++) {
        if (i != min_idx && i != max_idx) {
            tmp.push_back(cv::Point2f(point.at<float>(i, 0), point.at<float>(i, 1)));
        }
    }
    
    // Calculate diff (x - y for each point)
    float diff0 = tmp[0].x - tmp[0].y;
    float diff1 = tmp[1].x - tmp[1].y;
    
    if (diff0 < diff1) {
        poly.at<float>(1, 0) = tmp[0].x;
        poly.at<float>(1, 1) = tmp[0].y;
        poly.at<float>(3, 0) = tmp[1].x;
        poly.at<float>(3, 1) = tmp[1].y;
    } else {
        poly.at<float>(1, 0) = tmp[1].x;
        poly.at<float>(1, 1) = tmp[1].y;
        poly.at<float>(3, 0) = tmp[0].x;
        poly.at<float>(3, 1) = tmp[0].y;
    }
    
    return poly;
}

std::vector<std::vector<cv::Point2f>> Detection::filter_polygon(
    const std::vector<std::vector<cv::Point>>& points, 
    int height, 
    int width
) {
    std::vector<std::vector<cv::Point2f>> filtered_points;
    
    for (const auto& point_vec : points) {
        // Convert vector<cv::Point> to cv::Mat (4x2 matrix)
        cv::Mat point(4, 2, CV_32F);
        for (int i = 0; i < 4 && i < point_vec.size(); i++) {
            point.at<float>(i, 0) = static_cast<float>(point_vec[i].x);
            point.at<float>(i, 1) = static_cast<float>(point_vec[i].y);
        }
        
        // Apply transformations
        point = this->clockwise_order(point);
        point = this->clip(point, height, width);
        
        // Calculate width and height
        cv::Point2f p0(point.at<float>(0, 0), point.at<float>(0, 1));
        cv::Point2f p1(point.at<float>(1, 0), point.at<float>(1, 1));
        cv::Point2f p3(point.at<float>(3, 0), point.at<float>(3, 1));
        
        int w = static_cast<int>(cv::norm(p0 - p1));
        int h = static_cast<int>(cv::norm(p0 - p3));
        
        if (w <= 3 || h <= 3) {
            continue;
        }
        
        // Convert back to vector<cv::Point2f>
        std::vector<cv::Point2f> filtered_point;
        for (int i = 0; i < 4; i++) {
            filtered_point.push_back(cv::Point2f(
                point.at<float>(i, 0), 
                point.at<float>(i, 1)
            ));
        }
        
        filtered_points.push_back(filtered_point);
    }
    
    return filtered_points;
}

cv::Mat Detection::zero_pad(const cv::Mat& frame) {
    int h = frame.rows;
    int w = frame.cols;
    int c = frame.channels();

    int H = std::max(32, h);
    int W = std::max(32, w);

    cv::Mat pad = cv::Mat::zeros(H, W, frame.type());

    frame.copyTo(pad(cv::Rect(0, 0, w, h)));

    return pad;
}

cv::Mat Detection::resize_with_limit(const cv::Mat& image) {
    int h = image.rows;
    int w = image.cols;
    
    float ratio;
    if (std::max(h, w) > max_size) {
        if (h > w) {
            ratio = static_cast<float>(max_size) / h;
        } else {
            ratio = static_cast<float>(max_size) / w;
        }
    } else {
        ratio = 1.0f;
    }
    
    int resize_h = std::max(static_cast<int>(std::round(static_cast<int>(h * ratio) / 32) * 32), 32);
    int resize_w = std::max(static_cast<int>(std::round(static_cast<int>(w * ratio) / 32) * 32), 32);
        
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(resize_w, resize_h));
    
    return resized;
}

std::vector<float> Detection::prepareCHW(const cv::Mat& img) {
    std::vector<cv::Mat> channels;
    cv::split(img, channels);
    
    int h = img.rows;
    int w = img.cols;
    
    std::vector<float> chw(3 * h * w);
    
    // Channel 0
    for (int i = 0; i < h * w; i++) {
        chw[i] = channels[0].at<float>(i);
    }
    
    // Channel 1
    for (int i = 0; i < h * w; i++) {
        chw[h * w + i] = channels[1].at<float>(i);
    }
    
    // Channel 2
    for (int i = 0; i < h * w; i++) {
        chw[2 * h * w + i] = channels[2].at<float>(i);
    }
    
    return chw;
}

std::pair<std::vector<cv::Point2f>, float> Detection::get_min_boxes(const std::vector<cv::Point>& contour) {
        cv::RotatedRect bounding_box = cv::minAreaRect(contour);
        cv::Point2f vertices[4];
        bounding_box.points(vertices);
        
        // Sort by x coordinate
        std::vector<cv::Point2f> points(vertices, vertices + 4);
        std::sort(points.begin(), points.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
            return a.x < b.x;
        });
        
        // Determine indices
        int index_1, index_4;
        if (points[1].y > points[0].y) {
            index_1 = 0;
            index_4 = 1;
        } else {
            index_1 = 1;
            index_4 = 0;
        }
        
        int index_2, index_3;
        if (points[3].y > points[2].y) {
            index_2 = 2;
            index_3 = 3;
        } else {
            index_2 = 3;
            index_3 = 2;
        }
        
        std::vector<cv::Point2f> box = {
            points[index_1],
            points[index_2],
            points[index_3],
            points[index_4]
        };
        
        float min_side = std::min(bounding_box.size.width, bounding_box.size.height);
        
        return {box, min_side};
    }

float Detection::box_score(const cv::Mat& bitmap, const std::vector<cv::Point>& contour) {
    int h = bitmap.rows;
    int w = bitmap.cols;
        
    // Find bounding box
    int x1 = w - 1, y1 = h - 1, x2 = 0, y2 = 0;
    for (const auto& pt : contour) {
        x1 = std::min(x1, pt.x);
        y1 = std::min(y1, pt.y);
        x2 = std::max(x2, pt.x);
        y2 = std::max(y2, pt.y);
    }
        
    x1 = std::max(0, std::min(x1, w - 1));
    y1 = std::max(0, std::min(y1, h - 1));
    x2 = std::max(0, std::min(x2, w - 1));
    y2 = std::max(0, std::min(y2, h - 1));
        
    // Create mask
    cv::Mat mask = cv::Mat::zeros(y2 - y1 + 1, x2 - x1 + 1, CV_8U);
        
    // Adjust contour coordinates
    std::vector<cv::Point> adjusted_contour;
    for (const auto& pt : contour) {
        adjusted_contour.push_back(cv::Point(pt.x - x1, pt.y - y1));
    }
        
    // Fill polygon
    std::vector<std::vector<cv::Point>> contours = {adjusted_contour};
    cv::fillPoly(mask, contours, cv::Scalar(1));
        
    // Calculate mean
    cv::Rect roi(x1, y1, x2 - x1 + 1, y2 - y1 + 1);
    cv::Scalar mean_val = cv::mean(bitmap(roi), mask);
        
    return mean_val[0];
}


std::pair<std::vector<std::vector<cv::Point>>, std::vector<float>> 
    Detection::boxes_from_bitmap(const cv::Mat& output, const cv::Mat& mask, int dest_width, int dest_height) {
        cv::Mat mask_uint8;
        mask.convertTo(mask_uint8, CV_8U, 255);
        
        int height = mask_uint8.rows;
        int width = mask_uint8.cols;
        
        // Find contours
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask_uint8, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
        
        std::vector<std::vector<cv::Point>> boxes;
        std::vector<float> scores;
        
        for (size_t i = 0; i < contours.size(); i++) {
            auto [box_points, min_side] = get_min_boxes(contours[i]);
            
            if (min_side < min_size) {
                continue;
            }
            
            float score = box_score(output, contours[i]);
            if (score < box_thresh) {
                continue;
            }
            
            // Calculate polygon area and perimeter
            std::vector<cv::Point2f> points_f = box_points;
            double area = cv::contourArea(points_f);
            double perimeter = cv::arcLength(points_f, true);
            double distance = area / perimeter;
            
            // Offset using clipper
            ClipperLib::Path path;
            for (const auto& pt : box_points) {
                path.push_back(ClipperLib::IntPoint(
                    static_cast<ClipperLib::cInt>(pt.x * 1000),
                    static_cast<ClipperLib::cInt>(pt.y * 1000)
                ));
            }
            
            ClipperLib::ClipperOffset offset;
            offset.AddPath(path, ClipperLib::jtRound, ClipperLib::etClosedPolygon);
            
            ClipperLib::Paths solution;
            offset.Execute(solution, distance * 1.5 * 1000);
            
            if (solution.empty()) {
                continue;
            }
            
            // Convert back to cv::Point
            std::vector<cv::Point> expanded_points;
            for (const auto& pt : solution[0]) {
                expanded_points.push_back(cv::Point(pt.X / 1000, pt.Y / 1000));
            }
            
            auto [final_box, final_min_side] = get_min_boxes(expanded_points);
            
            if (final_min_side < min_size + 2) {
                continue;
            }
            
            // Scale to destination size and clip
            std::vector<cv::Point> scaled_box;
            for (const auto& pt : final_box) {
                int x = std::max(0, std::min(static_cast<int>(std::round(pt.x / width * dest_width)), dest_width));
                int y = std::max(0, std::min(static_cast<int>(std::round(pt.y / height * dest_height)), dest_height));
                scaled_box.push_back(cv::Point(x, y));
            }
            
            boxes.push_back(scaled_box);
            scores.push_back(score);
        }

        return {boxes, scores};
    }

cv::Mat Detection::onnxInfer(std::vector<float> input, int h, int w) {
    Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(
        OrtAllocatorType::OrtArenaAllocator,
        OrtMemType::OrtMemTypeDefault
    );

    std::vector<Ort::Value> inputTensors;
    std::vector<int64_t> inputTensorsShape = {1, 3, h, w};

    inputTensors.push_back(Ort::Value::CreateTensor<float>(
            memoryInfo,
            input.data(),
            input.size(),
            inputTensorsShape.data(),
            inputTensorsShape.size()
        ));

    std::vector<Ort::Value> outputTensors = session->Run(
            Ort::RunOptions{nullptr},
            inputNames.data(),
            inputTensors.data(),
            inputTensors.size(),
            outputNames.data(),
            outputNames.size()
        );

    std::cout << "Infer Success" << std::endl;

    float* outputData = outputTensors[0].GetTensorMutableData<float>();
    auto outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
    
    int output_h = outputShape[2];
    int output_w = outputShape[3];
    
    cv::Mat outputs(output_h, output_w, CV_32F, outputData);

    return outputs;
}

std::vector<cv::Point2f> Detection::sort_corners(const std::vector<cv::Point2f>& pts) {
    std::vector<cv::Point2f> sorted = pts;

    // sort by y (top vs bottom)
    std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) {
        return a.y < b.y;
    });

    cv::Point2f tl, tr, bl, br;
    if (sorted[0].x < sorted[1].x) {
        tl = sorted[0];
        tr = sorted[1];
    } else {
        tl = sorted[1];
        tr = sorted[0];
    }

    if (sorted[2].x < sorted[3].x) {
        bl = sorted[2];
        br = sorted[3];
    } else {
        bl = sorted[3];
        br = sorted[2];
    }

    return {tl, tr, br, bl};
}

cv::Mat Detection::crop_image(const cv::Mat& image, const std::vector<cv::Point2f>& points) {
    if (points.size() != 4) {
        throw std::invalid_argument("shape of points must be 4*2");
    }
    
    // Calculate crop width: max of top and bottom edge lengths
    float width1 = cv::norm(points[0] - points[1]);
    float width2 = cv::norm(points[2] - points[3]);
    int crop_width = static_cast<int>(std::max(width1, width2));
    
    // Calculate crop height: max of left and right edge lengths
    float height1 = cv::norm(points[0] - points[3]);
    float height2 = cv::norm(points[1] - points[2]);
    int crop_height = static_cast<int>(std::max(height1, height2));
    
    // Define destination points (rectangle)
    std::vector<cv::Point2f> pts_std = {
        cv::Point2f(0, 0),
        cv::Point2f(crop_width, 0),
        cv::Point2f(crop_width, crop_height),
        cv::Point2f(0, crop_height)
    };
    
    // Get perspective transformation matrix
    cv::Mat matrix = cv::getPerspectiveTransform(points, pts_std);
    
    // Warp perspective
    cv::Mat cropped;
    cv::warpPerspective(image, cropped, matrix, 
                       cv::Size(crop_width, crop_height),
                       cv::INTER_CUBIC, 
                       cv::BORDER_REPLICATE);
    
    int height = cropped.rows;
    int width = cropped.cols;
    
    if (height * 1.0 / width >= 1.5) {
        cv::rotate(cropped, cropped, cv::ROTATE_90_COUNTERCLOCKWISE);
    }
    
    return cropped;
}

std::vector<cv::Mat> Detection::Detect(cv::Mat frame) {
    cv::Mat rgb_frame;
    cv::cvtColor(frame, rgb_frame, cv::COLOR_BGR2RGB);

    int original_height = rgb_frame.rows;
    int original_width = rgb_frame.cols;

    if (original_height + original_width < 64) {
        rgb_frame = this->zero_pad(rgb_frame);
    }   

    rgb_frame = this->resize_with_limit(rgb_frame); 
    rgb_frame.convertTo(rgb_frame, CV_32F);

    cv::subtract(rgb_frame, mean, rgb_frame);
    cv::multiply(rgb_frame, std, rgb_frame); 

    std::vector<float> onnx_input = this->prepareCHW(rgb_frame); 

    cv::Mat detection_output = this->onnxInfer(onnx_input, rgb_frame.rows, rgb_frame.cols);

    cv::Mat mask_mat;
    cv::threshold(detection_output, mask_mat, this->mask_thresh, 1.0, cv::THRESH_BINARY);

    auto [boxes, scores] = this->boxes_from_bitmap(
        detection_output, 
        mask_mat, 
        original_width, 
        original_height
    );

    std::vector<std::vector<cv::Point2f>> filtered_boxes = this->filter_polygon(
        boxes, original_height, original_width
    );
    
    std::vector<cv::Mat> cropped_images;
    for (const auto& box : filtered_boxes) {
        std::vector<cv::Point2f> points = this->sort_corners(box); 
        cv::Mat cropped = crop_image(frame, points);
        cropped_images.push_back(cropped);
    }

    return cropped_images; 
}