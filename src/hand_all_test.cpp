#include <iomanip>
#include <iostream>
#include <memory>
#include <cmath>

// ROS 2
#include "rclcpp/rclcpp.hpp"
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <geometry_msgs/msg/pose.hpp>

// Eigen
#include <Eigen/Dense>
#include <Eigen/Core>
#include <Eigen/Geometry>

// Open3D
#include <open3d/Open3D.h>

// PCL & Conversions
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

// M_PI (円周率) を使うため
#define _USE_MATH_DEFINES
#include <math.h>

using std::placeholders::_1;
using namespace std::chrono_literals;

// Open3D -> PCL 変換関数
pcl::PointCloud<pcl::PointXYZ>::Ptr convertOpen3DToPCL(const std::shared_ptr<open3d::geometry::PointCloud>& open3d_pcd)
{   
    auto pcl_pcd = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    pcl_pcd->points.resize(open3d_pcd->points_.size());
    for (size_t i = 0; i < open3d_pcd->points_.size(); ++i)
    {
        pcl_pcd->points[i].x = static_cast<float>(open3d_pcd->points_[i].x());
        pcl_pcd->points[i].y = static_cast<float>(open3d_pcd->points_[i].y());
        pcl_pcd->points[i].z = static_cast<float>(open3d_pcd->points_[i].z());
    }
    return pcl_pcd;
}

// 行列計算関数
Eigen::Affine3f Matrix_computation(Eigen::Matrix<float, 3, 1> parallel_vec, Eigen::Matrix<int, 3, 1> rotation_vec_degree) 
{
    // Eigenの回転計算はラジアン単位で行うため、「度」からラジアンに変換します
    float angle_x_rad = static_cast<float>(rotation_vec_degree.x()) * M_PI / 180.0f;
    float angle_y_rad = static_cast<float>(rotation_vec_degree.y()) * M_PI / 180.0f;
    float angle_z_rad = static_cast<float>(rotation_vec_degree.z()) * M_PI / 180.0f;

    // 各軸周りの回転を表現するオブジェクトを作成します
    Eigen::AngleAxisf rot_x(angle_x_rad, Eigen::Vector3f::UnitX());
    Eigen::AngleAxisf rot_y(angle_y_rad, Eigen::Vector3f::UnitY());
    Eigen::AngleAxisf rot_z(angle_z_rad, Eigen::Vector3f::UnitZ());

    // 回転を合成して一つの回転(クォータニオン)にします Z -> Y -> X
    Eigen::Quaternionf rotation_q = rot_z * rot_y * rot_x;

    // 4x4の変換行列 M1 を作成します
    Eigen::Affine3f M1 = Eigen::Affine3f::Identity();

    // 次に並行移動を適用します
    M1.translate(parallel_vec);

    // 回転を適用します
    M1.rotate(rotation_q);

    return M1;
}

class hand_theory : public rclcpp::Node {
public:
    open3d::geometry::PointCloud cad_cloud_;
    open3d::geometry::PointCloud cad_cloud_1_;

    hand_theory() : Node("hand_theory")
    {
        // パラメータ宣言
        declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/finger_pp_t_A.STL");
        get_parameter("cad_path", cad_path_);

        declare_parameter<std::string>("cad_path_1", "/home/umelab2720/CAD_data/finger_pp_t_B.STL");
        get_parameter("cad_path_1", cad_path_1_);

        // Publisher / Timer 作成
        point_publisher_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/test/hand_position", 10);
        timer_ = this->create_wall_timer(100ms, std::bind(&hand_theory::timer_callback, this));

        // === 1つ目のCAD読み込み ===
        load_and_process_cad(cad_path_, cad_cloud_, 22000);

        // load_and_process_cad(cad_path_, cad_cloud_, 1000);

        // === 2つ目のCAD読み込み ===
        load_and_process_cad(cad_path_1_, cad_cloud_1_, 22000);

        // load_and_process_cad(cad_path_1_, cad_cloud_1_, 1000);
    }

private:
    // CAD読み込みとサンプリング処理を共通化
    void load_and_process_cad(const std::string& path, open3d::geometry::PointCloud& target_cloud, int total_points)
    {
        auto mesh_ptr = open3d::io::CreateMeshFromFile(path);
        if (!mesh_ptr) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load CAD file: %s", path.c_str());
            return; 
        }
        auto base_mesh = *mesh_ptr; 

        int layers = 10;
        int points_per = total_points / (layers * (layers + 1)/2);

        for (int i = 0; i < layers; ++i)
        {
            double layer_scale = 1.0 - (static_cast<double>(i) / layers);
            if (layer_scale <= 0.05) break; 

            auto temp_mesh = base_mesh; 
            temp_mesh.Scale(layer_scale, temp_mesh.GetCenter()); 

            int points_per_layer = points_per * (10 - i);
            auto layer_cloud = temp_mesh.SamplePointsUniformly(points_per_layer);

            target_cloud.points_.insert(
                target_cloud.points_.end(),
                layer_cloud->points_.begin(),
                layer_cloud->points_.end()
            );
        }

        // ユニット変換（1/100スケールダウン）
        for (auto& pt : target_cloud.points_) {
            pt /= 100.0;
        }
    }

    // タイマーコールバック（コンストラクタの外に出しました）
    void timer_callback()
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr combined_cloud(new pcl::PointCloud<pcl::PointXYZ>);

        // --- 1つ目のモデルの変換 ---
        Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << 0.16, -0.01, 1.31;

        // 1_1  0.16, -0.01, 1.31;

        Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 54, 0, -5;

        // 1_1  54, 0, -5;

        // cad_cloud_ をコピーして変換
        auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
        auto theory = Matrix_computation(parallel_vec, rotation_vec);
        Eigen::Matrix4d theory_matrix = theory.matrix().template cast<double>();

        pcd->Transform(theory_matrix);

        // PCL形式に変換して結合
        pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_1 = convertOpen3DToPCL(pcd);
        *combined_cloud += *pcl_cloud_1;

        // --- 2つ目のモデルの変換 ---
        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << -0.62, -0.10, 2.55;

        // 1_1  -0.52, -0.02, 2.55;
        // 1_2  -0.42, -0.02, 2.55;
        // 1_3  -0.62, -0.10, 2.55;
        // 2_1 2_2  -0.56, -0.02, 2.55;
        // 2_3  -0.60, -0.13, 2.55;
        // 3_2  -0.52, -0.02, 2.60;
        // 3_3  -0.54, -0.06, 2.60;
        // 4_1  -0.52, -0.02, 2.62;
        // 4_2  -0.45, -0.02, 2.62;

        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 40, 95, -7;

        // 1_1  50, 95, -7;
        // 1_2  60, 95, -7;
        // 1_3  40, 95, -7;
        // 2_1 2_2  47, 95, -7;
        // 2_3  40, 95, -7;
        // 3_2  50, 95, -7;
        // 3_3  49, 95, -7;
        // 4_1  50, 99, -7;
        // 4_2  55, 99, -7;

        // cad_cloud_ をコピーして変換
        pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
        theory = Matrix_computation(parallel_vec, rotation_vec);
        theory_matrix = theory.matrix().template cast<double>();

        pcd->Transform(theory_matrix);

        // PCL形式に変換して結合
        pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_2 = convertOpen3DToPCL(pcd);
        *combined_cloud += *pcl_cloud_2;

        // --- 3つ目のモデルの変換 ---
        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec <<  1.12, -0.225, 2.45;

        // 1_1 1_2   0.975, -0.10, 2.45;
        // 1_3  1.12, -0.225, 2.45;
        // 2_1  1.03, -0.10, 2.45;
        // 2_2  1.00, -0.10, 2.45;
        // 2_3  1.07, -0.19, 2.45;
        // 3_2  0.975, -0.10, 2.55;
        // 3_3  1.02, -0.15, 2.55;
        // 4_1  0.975, -0.10, 2.51;
        // 4_2  1.02, -0.15, 2.51;

        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 40, -96, -4;

        // 1_1 1_2  55, -96, -4;
        // 1_3  40, -96, -4;
        // 2_1  50, -96, -4;
        // 2_2  55, -96, -4;
        // 2_3  46, -96, -4;
        // 3_2  55, -106, -4;
        // 3_3  52, -106, -4;
        // 4_1  55, -100, -4;
        // 4_2  50, -100, -4;

        // cad_cloud_ をコピーして変換
        pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
        theory = Matrix_computation(parallel_vec, rotation_vec);
        theory_matrix = theory.matrix().template cast<double>();

        pcd->Transform(theory_matrix);

        // PCL形式に変換して結合
        pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_3 = convertOpen3DToPCL(pcd);
        *combined_cloud += *pcl_cloud_3;

        // --- 4つ目のモデルの変換 ---
        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << 0.20, 0.45, 1.4;

        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 104, 0, -5;

        // cad_cloud_ をコピーして変換
        pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
        theory = Matrix_computation(parallel_vec, rotation_vec);
        theory_matrix = theory.matrix().template cast<double>();

        pcd->Transform(theory_matrix);

        // PCL形式に変換して結合
        pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_4 = convertOpen3DToPCL(pcd);
        *combined_cloud += *pcl_cloud_4;

        // --- 5つ目のモデルの変換 ---
        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << -0.19, 0.30, 2.57;

        // 1_1  -0.50, 0.40, 2.57;
        // 1_2  -0.33, 0.45, 2.57;
        // 1_3  -0.19, 0.30, 2.57;
        // 2_1  -0.53, 0.43, 2.57;
        // 2_2  -0.50, 0.43, 2.57;
        // 2_3  0.40, 0.33, 2.57;
        // 3_2  -0.25, 0.40, 2.65;
        // 3_3  -0.10, 0.25, 2.65;
        // 4_1  -0.50, 0.40, 2.57;


        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 0, 95, -140;

        // 1_1  0, 95, -90;
        // 1_2  0, 95, -110;
        // 1_3  0, 95, -140;
        // 2_1  0, 95, -90;
        // 2_2  0, 95, -92;
        // 2_3  0, 95, -115;
        // 3_2  0, 95, -120;
        // 3_3  0, 95, -145;
        // 4_1  0, 95, -90;


        // cad_cloud_ をコピーして変換
        pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
        theory = Matrix_computation(parallel_vec, rotation_vec);
        theory_matrix = theory.matrix().template cast<double>();

        pcd->Transform(theory_matrix);

        // PCL形式に変換して結合
        pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_5 = convertOpen3DToPCL(pcd);
        *combined_cloud += *pcl_cloud_5;

        // --- 6つ目のモデルの変換 ---
        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << 0.68, 0.18, 2.46;

        // 1_1  0.975, 0.345, 2.46;
        // 1_2  0.80, 0.36, 2.46;
        // 1_3  0.68, 0.18, 2.46;
        // 2_2  0.81, 0.36, 2.46;
        // 2_3  0.64, 0.21, 2.46;
        // 3_2  0.76, 0.345, 2.55;
        // 3_3  0.60, 0.20, 2.55;
        // 4_2  0.92, 0.33, 2.50;

        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 145, -90, -4;

        // 1_1  92, -90, -4;
        // 1_2  114, -90, -4;
        // 1_3  145, -90, -4;
        // 2_2  108, -90, -4;
        // 2_3  140, -90, -4;
        // 3_2  114, -93, -4;
        // 3_3  142, -93, -4;
        // 4_2  105, -90, -4;

        // cad_cloud_ をコピーして変換
        pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
        theory = Matrix_computation(parallel_vec, rotation_vec);
        theory_matrix = theory.matrix().template cast<double>();

        pcd->Transform(theory_matrix);

        // PCL形式に変換して結合
        pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_6 = convertOpen3DToPCL(pcd);
        *combined_cloud += *pcl_cloud_6;

        // --- ROSメッセージへの変換とPublish ---
        sensor_msgs::msg::PointCloud2 output_msg;
        pcl::toROSMsg(*combined_cloud, output_msg);

        output_msg.header.frame_id = "camera_link"; // 適切なフレームIDに変更してください (例: map, base_link)
        output_msg.header.stamp = this->now();

        point_publisher_->publish(output_msg);
    }

    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_;
    rclcpp::TimerBase::SharedPtr timer_;
    std::string cad_path_;
    std::string cad_path_1_;
};

int main(int argc, char *argv[])
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<hand_theory>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}