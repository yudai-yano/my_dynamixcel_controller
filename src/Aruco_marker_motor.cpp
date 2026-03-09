#include <Eigen/Dense>
#include <vector>
#include <geometry_msgs/msg/pose.hpp>
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include <cv_bridge/cv_bridge.h>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/opencv.hpp>
#include <image_transport/image_transport.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include "my_dynamixel_controller/msg/aruco_pose_array.hpp"
#include "geometry_msgs/msg/pose.hpp"

using namespace std::chrono_literals;

// pclからEigenの3次元座標変換
std::vector<Eigen::Vector3f> pclToEigenVector3f(const pcl::PointCloud<pcl::PointXYZ> &cloud)
{
    std::vector<Eigen::Vector3f> points;
    points.reserve(cloud.size());
    for (const auto &p : cloud.points)
    {
        points.emplace_back(p.x, p.y, p.z);
    }
    return points;
}

// point3fからEigenの3次元座標変換
std::vector<Eigen::Vector3f> cvPoint3fVectorToEigenVector3fVector(const std::vector<cv::Point3f> &cv_points)
{
    std::vector<Eigen::Vector3f> eigen_points;
    eigen_points.reserve(cv_points.size()); // メモリ事前確保で高速化

    for (const auto& p : cv_points)
    {
        eigen_points.emplace_back(p.x, p.y, p.z);
    }
    return eigen_points;
}

// 例：corners と ids を id 昇順にソートする関数
void sortArucoMarkersById(std::vector<std::vector<cv::Point2f>>& corners, std::vector<int>& ids)
{
    // ids と corners をまとめて扱うためにインデックスを作成
    std::vector<size_t> indices(ids.size());
    for (size_t i = 0; i < indices.size(); ++i)
    {
        indices[i] = i;
    }

    // ids の値を基準にインデックスをソート
    std::sort(indices.begin(), indices.end(), [&](size_t a, size_t b) {
            return ids[a] < ids[b];
        });

    // ソート済みのcorners, idsを格納するための一時配列
    std::vector<std::vector<cv::Point2f>> sorted_corners;
    std::vector<int> sorted_ids;

    sorted_corners.reserve(corners.size());
    sorted_ids.reserve(ids.size());

    for (size_t i : indices)
    {
        sorted_corners.push_back(corners[i]);
        sorted_ids.push_back(ids[i]);
    }

    // 元の配列に戻す
    corners = std::move(sorted_corners);
    ids = std::move(sorted_ids);
}

// アルコマーカーの座標と姿勢を推定
// やること 入力変数の初期値設定
geometry_msgs::msg::Pose estimatePoseFromMarkerCorners(const std::vector<cv::Point3f> &corner, float marker_size)
// 入力は実測3D座標とマーカーの長さ　&measured_points
{
    using namespace Eigen;
    std::vector<Eigen::Vector3f> measured_points = cvPoint3fVectorToEigenVector3fVector(corner);

    geometry_msgs::msg::Pose pose;

    // ==== 2. 基準座標系の4隅位置 ====
    std::vector<Vector3f> model_points = 
    {
        {-marker_size/2,  marker_size/2, 0}, // 左上
        { marker_size/2,  marker_size/2, 0}, // 右上
        { marker_size/2, -marker_size/2, 0}, // 右下
        {-marker_size/2, -marker_size/2, 0}  // 左下
    };
    try
    {   
        // ==== 3. z=0 の実測点を除外 ====
        std::vector<Vector3f> valid_model_points;
        std::vector<Vector3f> valid_measured_points;
        std::vector<Vector3f> invalid_model_points;
        std::vector<Vector3f> invalid_measured_points;
        for (size_t i = 0; i < measured_points.size(); ++i)
        {
            if (std::abs(measured_points[i].z()) > 1e-6)
            { 
                // zが0じゃない
                valid_model_points.push_back(model_points[i]);
                valid_measured_points.push_back(measured_points[i]);
            }
            else
            {
                // zが0だった場合の処理
                invalid_model_points.push_back(model_points[i]);
                invalid_measured_points.push_back(measured_points[i]);
            }

        }

        // ==== 4. 残った点の数チェック ====
        if (valid_model_points.size() < 3)
        {
            /*
            エラーの処理
            そもそも深度取れてないとx,yも0になるから意味がない
            */
            if (valid_model_points.size() == 2)
            {
                throw std::out_of_range("if add one more point, it would work.");
            }
            else
            {
                throw std::runtime_error("Need at least 4 valid points for pose estimation.");
            }
            
            // throw std::runtime_error("Need at least 4 valid points for pose estimation.");
            
        }

        // ==== 5. 重心計算 ====
        Vector3f centroid_model = Vector3f::Zero();
        Vector3f centroid_measured = Vector3f::Zero();
        for (size_t i = 0; i < valid_model_points.size(); i++)
        {
            centroid_model += valid_model_points[i];
            centroid_measured += valid_measured_points[i];
        }
        centroid_model /= static_cast<float>(valid_model_points.size());
        centroid_measured /= static_cast<float>(valid_measured_points.size());

        // ==== 6. 中心合わせ ====
        MatrixXf P(3, valid_model_points.size());
        MatrixXf Q(3, valid_measured_points.size());
        for (size_t i = 0; i < valid_model_points.size(); i++)
        {
            P.col(i) = valid_model_points[i] - centroid_model;
            Q.col(i) = valid_measured_points[i] - centroid_measured;
        }

        // ==== 7. SVDで回転計算 ====
        Matrix3f H = P * Q.transpose();
        JacobiSVD<Matrix3f> svd(H, ComputeFullU | ComputeFullV);
        Matrix3f R = svd.matrixV() * svd.matrixU().transpose();

        if (R.determinant() < 0)
        {
            Matrix3f V = svd.matrixV();
            V.col(2) *= -1;
            R = V * svd.matrixU().transpose();
        }

        // ==== 8. 並進ベクトル ====
        Vector3f t = centroid_measured - R * centroid_model;

        // ==== 9. Poseに変換 ====
        Eigen::Quaternionf q(R);
        pose.position.x = t.x();
        pose.position.y = t.y();
        pose.position.z = t.z();
        pose.orientation.x = q.x();
        pose.orientation.y = q.y();
        pose.orientation.z = q.z();
        pose.orientation.w = q.w();

        return pose;
    }
    catch (const std::runtime_error& e)
    {
        std::cerr << "例外発生: " << e.what() << std::endl;
        for (size_t i = 0; i < corner.size(); ++i)
        {
            std::cout << "Point " << i << ": ("
                        << corner[i].x << ", "
                        << corner[i].y << ", "
                        << corner[i].z << ")\n";
        }
        // ここで例外処理

        geometry_msgs::msg::Pose pose;
        pose.position.x = 0.0;
        pose.position.y = 0.0;
        pose.position.z = 0.0;

        pose.orientation.x = 0.0;
        pose.orientation.y = 0.0;
        pose.orientation.z = 0.0;
        pose.orientation.w = 1.0;  // 単位クォータニオン（回転なし）

        return pose;
    }
}

geometry_msgs::msg::Pose add_center_estimatePoseFromMarkerCorners(const std::vector<cv::Point3f> &corner, cv::Point3f &center, float marker_size)
// 入力は実測3D座標とマーカーの長さ　&measured_points
{
    using namespace Eigen;
    std::vector<Eigen::Vector3f> measured_points = cvPoint3fVectorToEigenVector3fVector(corner);

    geometry_msgs::msg::Pose pose;

    // ==== 2. 基準座標系の4隅位置 ====
    std::vector<Vector3f> model_points = 
    {
        {-marker_size/2,  marker_size/2, 0}, // 左上
        { marker_size/2,  marker_size/2, 0}, // 右上
        { marker_size/2, -marker_size/2, 0}, // 右下
        {-marker_size/2, -marker_size/2, 0}  // 左下
    };

    Vector3f center_point = {0, 0, 0};
   
    // ==== 3. z=0 の実測点を除外 ====
    std::vector<Vector3f> valid_model_points;
    std::vector<Vector3f> valid_measured_points;
    for (size_t i = 0; i < measured_points.size(); ++i)
    {
        if (std::abs(measured_points[i].z()) > 1e-6)
        { 
            // zが0じゃない
            valid_model_points.push_back(model_points[i]);
            valid_measured_points.push_back(measured_points[i]);
        }
    }

    valid_model_points.push_back(center_point);
    valid_measured_points.push_back(Eigen::Vector3f(center.x, center.y, center.z));

    // ==== 5. 重心計算 ====
    Vector3f centroid_model = Vector3f::Zero();
    Vector3f centroid_measured = Vector3f::Zero();
    for (size_t i = 0; i < valid_model_points.size(); i++)
    {
        centroid_model += valid_model_points[i];
        centroid_measured += valid_measured_points[i];
    }
    centroid_model /= static_cast<float>(valid_model_points.size());
    centroid_measured /= static_cast<float>(valid_measured_points.size());

    // ==== 6. 中心合わせ ====
    MatrixXf P(3, valid_model_points.size());
    MatrixXf Q(3, valid_measured_points.size());
    for (size_t i = 0; i < valid_model_points.size(); i++)
    {
        P.col(i) = valid_model_points[i] - centroid_model;
        Q.col(i) = valid_measured_points[i] - centroid_measured;
    }

    // ==== 7. SVDで回転計算 ====
    Matrix3f H = P * Q.transpose();
    JacobiSVD<Matrix3f> svd(H, ComputeFullU | ComputeFullV);
    Matrix3f R = svd.matrixV() * svd.matrixU().transpose();

    if (R.determinant() < 0)
    {
        Matrix3f V = svd.matrixV();
        V.col(2) *= -1;
        R = V * svd.matrixU().transpose();
    }

    // ==== 8. 並進ベクトル ====
    Vector3f t = centroid_measured - R * centroid_model;

    // ==== 9. Poseに変換 ====
    Eigen::Quaternionf q(R);
    pose.position.x = t.x();
    pose.position.y = t.y();
    pose.position.z = t.z();
    pose.orientation.x = q.x();
    pose.orientation.y = q.y();
    pose.orientation.z = q.z();
    pose.orientation.w = q.w();

    return pose;
}

using namespace std::chrono_literals;

std::pair<std::vector<std::vector<cv::Point2f>>, std::vector<int>> recognizeArMarker(cv::Mat input_img)
{
    cv::Ptr<cv::aruco::DetectorParameters> parameters = cv::aruco::DetectorParameters::create();
    cv::Ptr<cv::aruco::Dictionary> dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_100);

    std::vector<std::vector<cv::Point2f>> corners, rejectedCandidates;
    std::vector<int> ids;

    cv::Point2f center;
    cv::Point2f corner_1;

    // ArUcoマーカの検出
    cv::aruco::detectMarkers(input_img, dictionary, corners, ids, parameters, rejectedCandidates);

    sortArucoMarkersById(corners, ids);

    if(ids.size() > 0)
    {
        cv::Mat output_img = input_img.clone();
        // ArUcoマーカの検出結果の描画
        cv:: aruco::drawDetectedMarkers(output_img, corners, ids);
        //cv::imshow("recognition aruco marker", output_img);
        std::cout << "検出されたマーカーの情報:\n";
        for (size_t i = 0; i < ids.size(); ++i)
        {
            std::cout << "id_i" << i << "\n";
            std::cout << "マーカーID: " << ids[i] << "\n";
            std::cout << "コーナー座標:\n";
            for (size_t j = 0; j < corners[i].size(); ++j) 
            {
                std::cout << "  コーナー " << j + 1 << ": (" 
                          << corners[i][j].x << ", " 
                          << corners[i][j].y << ")\n";
            }
            std::cout << "----------------------\n";

            corner_1.x = corners[i][0].x;
            corner_1.y = corners[i][0].y;

            // コーナー座標を取得
            const auto& corner = corners[i];

            // コーナーの4点を線で結んで四角形を描画
            for (size_t j = 0; j < 4; ++j) 
            {
                cv::line(output_img, corner[j], corner[(j + 1) % 4], cv::Scalar(0, 255, 0), 2);
            }

            // マーカーIDを画像上に描画
            cv::Point2f center_13 = (corner[0] + corner[2]) * 0.5; 
            cv::Point2f center_24 = (corner[1] + corner[3]) * 0.5; // 対角線の中点を計算
            center = (center_13 + center_24) * 0.5;
            cv::putText(output_img, std::to_string(ids[i]), center, cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);

            // std::cout << "中心 : ( " << center.x << " , " << center.y << " )" << std::endl;
        }
        cv::imshow("recognition aruco marker", output_img);
        cv::waitKey(1);
    }
    else 
    {
        std::cout << "マーカーが検出されませんでした。\n";
    }

    return std::make_pair(corners, ids);
}

std::pair<std::vector<std::vector<cv::Point2f>>, std::vector<int>> recognizeArMarker_1(cv::Mat input_img)
{
    cv::Ptr<cv::aruco::DetectorParameters> parameters = cv::aruco::DetectorParameters::create();
    cv::Ptr<cv::aruco::Dictionary> dictionary = cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_100);

    std::vector<std::vector<cv::Point2f>> corners, rejectedCandidates;
    std::vector<int> ids;

    cv::Point2f center;
    cv::Point2f corner_1;

    // ArUcoマーカの検出
    cv::aruco::detectMarkers(input_img, dictionary, corners, ids, parameters, rejectedCandidates);

    sortArucoMarkersById(corners, ids);

    if(ids.size() > 0)
    {
        cv::Mat output_img = input_img.clone();
        // ArUcoマーカの検出結果の描画
        cv:: aruco::drawDetectedMarkers(output_img, corners, ids);
        //cv::imshow("recognition aruco marker", output_img);
        std::cout << "検出されたマーカーの情報:\n";
        for (size_t i = 0; i < ids.size(); ++i)
        {
            std::cout << "id_i" << i << "\n";
            std::cout << "マーカーID: " << ids[i] << "\n";
            std::cout << "コーナー座標:\n";
            for (size_t j = 0; j < corners[i].size(); ++j) 
            {
                std::cout << "  コーナー " << j + 1 << ": (" 
                          << corners[i][j].x << ", " 
                          << corners[i][j].y << ")\n";
            }
            std::cout << "----------------------\n";

            corner_1.x = corners[i][0].x;
            corner_1.y = corners[i][0].y;

            // コーナー座標を取得
            const auto& corner = corners[i];

            // コーナーの4点を線で結んで四角形を描画
            for (size_t j = 0; j < 4; ++j) 
            {
                cv::line(output_img, corner[j], corner[(j + 1) % 4], cv::Scalar(0, 255, 0), 2);
            }

            // マーカーIDを画像上に描画
            cv::Point2f center_13 = (corner[0] + corner[2]) * 0.5; 
            cv::Point2f center_24 = (corner[1] + corner[3]) * 0.5; // 対角線の中点を計算
            center = (center_13 + center_24) * 0.5;
            cv::putText(output_img, std::to_string(ids[i]), center, cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(0, 0, 255), 2);

            // std::cout << "中心 : ( " << center.x << " , " << center.y << " )" << std::endl;
        }
        cv::imshow("recognition aruco marker_1", output_img);
        cv::waitKey(1);
    }
    else 
    {
        std::cout << "マーカーが検出されませんでした。\n";
    }

    return std::make_pair(corners, ids);
}

std::vector<std::vector<cv::Point3f>> generatePointCloud(cv::Mat depth_image, std::vector<std::vector<cv::Point2f>> corners, std::vector<int> ids)
{
    const float depth_scale = 0.01f; // 深度スケール
    const float fx = 430.06646728515625f; // カメラの焦点距離
    const float fy = 430.06646728515625f;
    const float cx = 416.6250305175781f; // 画像中心のx座標
    const float cy = 239.69935607910156f; // 画像中心のy座標
    //const float adj_x = 410.0f;
    std::vector<std::vector<float>> coordinate;
    std::vector<float> coordinate_a;        

    coordinate = {};

    
    /*
    if ((center.x == 0.0f && center.y == 0.0f) or (corner_1.x == 0.0f && corner_1.y == 0.0f))
    {}
    else
    */
    std::vector<std::vector<cv::Point3f>> aruco_marker;

    for (size_t i = 0; i < ids.size(); ++i)
    {
        std::vector<cv::Point3f> aruco_1_marker;

        for (size_t j = 0; j < 4; ++j)
        {
            const float aruco_corner_1_width = corners[i][j].x;
            const float aruco_corner_1_height = corners[i][j].y;
            uint16_t depth_corner_1_value = depth_image.at<uint16_t>(aruco_corner_1_height, aruco_corner_1_width);
            pcl::PointXYZRGB aruco_corner_1_point;
            aruco_corner_1_point.z = depth_corner_1_value * depth_scale;
            aruco_corner_1_point.x = (aruco_corner_1_width - cx) *aruco_corner_1_point.z/ fx;
            aruco_corner_1_point.y = (aruco_corner_1_height - cy) *aruco_corner_1_point.z/ fy;

            cv::Point3f corner;
            corner = {aruco_corner_1_point.x, aruco_corner_1_point.y, aruco_corner_1_point.z};

            aruco_1_marker.push_back(corner);
        }
        aruco_marker.push_back(aruco_1_marker);
    }
    return aruco_marker;
}

std::vector<std::vector<cv::Point3f>> generatePointCloud_1(cv::Mat depth_image, std::vector<std::vector<cv::Point2f>> corners, std::vector<int> ids)
{
    const float depth_scale = 0.01f; // 深度スケール
    const float fx = 430.06646728515625f; // カメラの焦点距離
    const float fy = 430.06646728515625f;
    const float cx = 416.6250305175781f; // 画像中心のx座標
    const float cy = 239.69935607910156f; // 画像中心のy座標
    //const float adj_x = 410.0f;
    std::vector<std::vector<float>> coordinate;
    std::vector<float> coordinate_a;        

    coordinate = {};

    Eigen::Matrix3d R;
    R << -0.99409504, 0.0968394, 0.05818553,
            0.0968394, 0.9907704, 0.09484802,
            -0.04896097, 0.0999226, -0.99378987;

    Eigen::Vector3d T;
    T << -0.00100049688,
            -0.156055238,
            4.21741469;
    
    /*
    if ((center.x == 0.0f && center.y == 0.0f) or (corner_1.x == 0.0f && corner_1.y == 0.0f))
    {}
    else
    */
    std::vector<std::vector<cv::Point3f>> aruco_marker;

    for (size_t i = 0; i < ids.size(); ++i)
    {
        std::vector<cv::Point3f> aruco_1_marker;

        for (size_t j = 0; j < 4; ++j)
        {
            const float aruco_corner_1_width = corners[i][j].x;
            const float aruco_corner_1_height = corners[i][j].y;
            uint16_t depth_corner_1_value = depth_image.at<uint16_t>(aruco_corner_1_height, aruco_corner_1_width);
            pcl::PointXYZRGB aruco_corner_1_point;
            aruco_corner_1_point.z = depth_corner_1_value * depth_scale;
            aruco_corner_1_point.x = (aruco_corner_1_width - cx) * aruco_corner_1_point.z/ fx;
            aruco_corner_1_point.y = (aruco_corner_1_height - cy) * aruco_corner_1_point.z/ fy;

            /*
            if (aruco_corner_1_point.z > 0.001)
            {   
                aruco_corner_1_point.z = aruco_corner_1_point.z * (-1);
                aruco_corner_1_point.x = aruco_corner_1_point.x * (-1);

                Eigen::Vector3d point_in(aruco_corner_1_point.x, aruco_corner_1_point.y, aruco_corner_1_point.z);
                Eigen::Vector3d point_out = R * point_in + T;

                aruco_corner_1_point.x = point_out.x();
                aruco_corner_1_point.y = point_out.y();
                aruco_corner_1_point.z = point_out.z();
            }
                */
            
            Eigen::Vector3d point_in(aruco_corner_1_point.x, aruco_corner_1_point.y, aruco_corner_1_point.z);
            Eigen::Vector3d point_out = R * point_in + T;

            aruco_corner_1_point.x = point_out.x();
            aruco_corner_1_point.y = point_out.y();
            aruco_corner_1_point.z = point_out.z();

            cv::Point3f corner;
            corner = {aruco_corner_1_point.x, aruco_corner_1_point.y, aruco_corner_1_point.z};

            aruco_1_marker.push_back(corner);
        }
        aruco_marker.push_back(aruco_1_marker);
    }
    return aruco_marker;
}

cv::Point3f generatePointCloud_center(cv::Mat depth_image, std::vector<cv::Point2f> corner)
{
    const float depth_scale = 0.01f; // 深度スケール
    const float fx = 430.06646728515625f; // カメラの焦点距離
    const float fy = 430.06646728515625f;
    const float cx = 416.6250305175781f; // 画像中心のx座標
    const float cy = 239.69935607910156f; // 画像中心のy座標    

    cv::Point3f aruco_marker_center;

    float sum_x = 0.0f;
    float sum_y = 0.0f;

    for (const auto& p : corner)
    {
        sum_x += p.x;
        sum_y += p.y;
    }

    float aruco_center_width = sum_x / corner.size();
    float aruco_center_height = sum_y / corner.size();

    uint16_t depth_aruco_center_value = depth_image.at<uint16_t>(aruco_center_height, aruco_center_width);
    pcl::PointXYZRGB aruco_corner_1_point;
    aruco_marker_center.z = depth_aruco_center_value * depth_scale;
    aruco_marker_center.x = (aruco_center_width - cx) * aruco_marker_center.z/ fx;
    aruco_marker_center.y = (aruco_center_height - cy) * aruco_marker_center.z/ fy;

    return aruco_marker_center;
}

cv::Point3f generatePointCloud_center_1(cv::Mat depth_image, std::vector<cv::Point2f> corner)
{
    const float depth_scale = 0.01f; // 深度スケール
    const float fx = 430.06646728515625f; // カメラの焦点距離
    const float fy = 430.06646728515625f;
    const float cx = 416.6250305175781f; // 画像中心のx座標
    const float cy = 239.69935607910156f; // 画像中心のy座標    

    cv::Point3f aruco_marker_center;

    Eigen::Matrix3d R;
    R << 0.99516628, 0.08929928, 0.04086205,
        -0.08550083, 0.9925506, -0.08679233,
        -0.04830814, 0.08287906, 0.99538806;

    Eigen::Vector3d T;
    T << 0.17977373,
        -0.18313155,
        4.13406023;

    float sum_x = 0.0f;
    float sum_y = 0.0f;

    for (const auto& p : corner)
    {
        sum_x += p.x;
        sum_y += p.y;
    }

    float aruco_center_width = sum_x / corner.size();
    float aruco_center_height = sum_y / corner.size();

    uint16_t depth_aruco_center_value = depth_image.at<uint16_t>(aruco_center_height, aruco_center_width);
    pcl::PointXYZRGB aruco_corner_1_point;
    aruco_marker_center.z = depth_aruco_center_value * depth_scale;
    aruco_marker_center.x = (aruco_center_width - cx) * aruco_marker_center.z/ fx;
    aruco_marker_center.y = (aruco_center_height - cy) * aruco_marker_center.z/ fy;

    if (aruco_marker_center.z > 0.001)
    {   
        aruco_marker_center.z = aruco_marker_center.z * (-1);
        aruco_marker_center.x = aruco_marker_center.x * (-1);

        Eigen::Vector3d point_in(aruco_marker_center.x, aruco_marker_center.y, aruco_marker_center.z);
        Eigen::Vector3d point_out = R * point_in + T;

        aruco_marker_center.x = point_out.x();
        aruco_marker_center.y = point_out.y();
        aruco_marker_center.z = point_out.z();
    }

    return aruco_marker_center;
}

my_dynamixel_controller::msg::ArucoPoseArray makeArucoPoseArray(const std::vector<geometry_msgs::msg::Pose>& aruco_pose, const std::vector<int>& aruco_ids)
{
    my_dynamixel_controller::msg::ArucoPoseArray msg;

    std::cout << "aruco_pose : " << aruco_pose.size() << ", aruco_ids : " << aruco_ids.size() << std::endl;

    if (aruco_pose.size() != aruco_ids.size())
    {
        throw std::runtime_error("aruco_pose and aruco_ids must have the same size");
    }

    for (size_t i = 0; i < aruco_pose.size(); ++i)
    {
        std::cout << "make publish data" << std::endl;
        my_dynamixel_controller::msg::ArucoPose p;
        p.id = aruco_ids[i];
        p.pose = aruco_pose[i];
        msg.poses.push_back(p);
    }

    return msg;
}

class MinimalImageSubscriber : public rclcpp::Node
{
    public:
        cv::Mat cv_color_image;
        cv::Mat cv_depth_image;
        cv::Mat cv_color_image_1;
        cv::Mat cv_depth_image_1;
        std::vector<std::vector<cv::Point2f>> aruco_corners;
        cv::Point2f aruco_center;
        std::vector<int> aruco_ids;
        std::vector<std::vector<cv::Point2f>> aruco_corners_1;
        cv::Point2f aruco_center_1;
        std::vector<int> aruco_ids_1;
        pcl::PointCloud<pcl::PointXYZRGB> point_cloud;
        std::vector<std::vector<cv::Point3f>> aruco_marker_point;
        std::vector<std::vector<cv::Point3f>> aruco_marker_point_1;
        std::vector<geometry_msgs::msg::Pose> result_aruco_pose;
        MinimalImageSubscriber() : Node("opencv_image_subscriber")
        {
            // Initialize subscriber
            color_subscriber_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera1/camera/color/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Color_image_callback, this, std::placeholders::_1));
            depth_subscriber_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera1/camera/depth/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Depth_image_callback, this, std::placeholders::_1));
            color_subscriber_1_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera2/camera/color/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Color_image_callback_1, this, std::placeholders::_1));
            depth_subscriber_1_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera2/camera/depth/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Depth_image_callback_1, this, std::placeholders::_1));
            pose_publisher_ = 
                this->create_publisher<my_dynamixel_controller::msg::ArucoPoseArray>("aruco_poses", 10);
            timer_ = this->create_wall_timer(
                100ms, std::bind(&MinimalImageSubscriber::timer_callback, this));
        }

    private:
        void Color_image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
        {
            try 
            {
                // Convert ROS image message to OpenCV image
                cv_color_image = cv_bridge::toCvCopy(msg, "bgr8")->image;

                // Display image
                cv::imshow("Subscribed Image", cv_color_image);
                cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process

            } 
            catch (cv_bridge::Exception& e) 
            {
                RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8'.", msg->encoding.c_str());
            }
        }

        void Depth_image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
        {
            try 
            {
                // Convert ROS image message to OpenCV image
                cv_depth_image = cv_bridge::toCvCopy(msg)->image;

                // Display image
                cv::imshow("Subscribed Depth Image", cv_depth_image);
                cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
            } 
            catch (cv_bridge::Exception& e) 
            {
                RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in depth.", msg->encoding.c_str());
            }

            //point_cloud = generatePointCloud(cv_color_image, cv_depth_image, cv_real_image);
        }

        void Color_image_callback_1(const sensor_msgs::msg::Image::SharedPtr msg)
        {
            try 
            {
                // Convert ROS image message to OpenCV image
                cv_color_image_1 = cv_bridge::toCvCopy(msg, "bgr8")->image;

                // Display image
                cv::imshow("Subscribed Image_1", cv_color_image_1);
                cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process

            } 
            catch (cv_bridge::Exception& e) 
            {
                RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8'.", msg->encoding.c_str());
            }
        }

        void Depth_image_callback_1(const sensor_msgs::msg::Image::SharedPtr msg)
        {
            try 
            {
                // Convert ROS image message to OpenCV image
                cv_depth_image_1 = cv_bridge::toCvCopy(msg)->image;

                // Display image
                cv::imshow("Subscribed Depth Image_1", cv_depth_image_1);
                cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
            } 
            catch (cv_bridge::Exception& e) 
            {
                RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in depth.", msg->encoding.c_str());
            }

            //point_cloud = generatePointCloud(cv_color_image, cv_depth_image, cv_real_image);
        }

        void timer_callback()
        {
            std::pair<std::vector<std::vector<cv::Point2f>>, std::vector<int>> aruco = recognizeArMarker(cv_color_image);
            aruco_corners = aruco.first;
            aruco_ids = aruco.second;
            // std::cout << "テスト" << std::endl;

            std::pair<std::vector<std::vector<cv::Point2f>>, std::vector<int>> aruco_1 = recognizeArMarker_1(cv_color_image_1);
            aruco_corners_1 = aruco_1.first;
            aruco_ids_1 = aruco_1.second;

            aruco_marker_point = generatePointCloud(cv_depth_image, aruco_corners, aruco_ids);
            aruco_marker_point_1 = generatePointCloud_1(cv_depth_image_1, aruco_corners_1, aruco_ids_1);

            for (size_t i = 0; i < aruco_ids.size(); i++)
            {
                std::vector<cv::Point3f> aruco_marker_1;
                aruco_marker_1 = aruco_marker_point[i];

                geometry_msgs::msg::Pose result_pose;
                try
                {
                    result_pose = estimatePoseFromMarkerCorners(aruco_marker_1, 0.14);
                }
                catch (const std::out_of_range& e)
                {
                    std::cout << "重心座標で補正" << std::endl;
                    cv::Point3f center_gravity_point;
                    center_gravity_point = generatePointCloud_center(cv_depth_image, aruco_corners[i]);

                    result_pose = add_center_estimatePoseFromMarkerCorners(aruco_marker_1, center_gravity_point, 0.14);
                }

                result_aruco_pose.push_back(result_pose);

                // std::cout << i << std::endl;
            }

            for (size_t i = 0; i < aruco_ids_1.size(); i++)
            {
                std::vector<cv::Point3f> aruco_marker_2;
                aruco_marker_2 = aruco_marker_point_1[i];

                if (i == 0)
                {
                    for (size_t j = 0; j < aruco_marker_2.size(); ++j)
                    {
                        std::cout << "Point " << j << ": ("
                                << aruco_marker_2[j].x << ", "
                                << aruco_marker_2[j].y << ", "
                                << aruco_marker_2[j].z << ")\n";
                    }
                }

                geometry_msgs::msg::Pose result_pose_1;
                try
                {
                    result_pose_1 = estimatePoseFromMarkerCorners(aruco_marker_2, 0.14);
                }
                catch (const std::out_of_range& e)
                {
                    std::cout << "重心座標で補正" << std::endl;
                    cv::Point3f center_gravity_point_1;
                    center_gravity_point_1 = generatePointCloud_center_1(cv_depth_image_1, aruco_corners_1[i]);

                    result_pose_1 = add_center_estimatePoseFromMarkerCorners(aruco_marker_2, center_gravity_point_1, 0.14);
                }

                result_aruco_pose.push_back(result_pose_1);

                // std::cout << i << std::endl;
            }

            aruco_ids.insert(aruco_ids.end(), aruco_ids_1.begin(), aruco_ids_1.end());

            for (size_t i = 0; i < result_aruco_pose.size(); ++i)
            {
                const auto& p = result_aruco_pose[i];
                std::cout << "Pose " << i << ":\n";
                std::cout << "  position: x=" << p.position.x
                          << ", y=" << p.position.y
                          << ", z=" << p.position.z << "\n";
                std::cout << "  orientation: x=" << p.orientation.x
                          << ", y=" << p.orientation.y
                          << ", z=" << p.orientation.z
                          << ", w=" << p.orientation.w << "\n";
            }

            auto aruco_msg = makeArucoPoseArray(result_aruco_pose, aruco_ids);
            pose_publisher_->publish(aruco_msg);

            result_aruco_pose.clear();
        }

        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_subscriber_;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_subscriber_;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_subscriber_1_;
        rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_subscriber_1_;
        rclcpp::TimerBase::SharedPtr timer_;
        rclcpp::Publisher<my_dynamixel_controller::msg::ArucoPoseArray>::SharedPtr pose_publisher_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MinimalImageSubscriber>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}

