#include <iomanip>
#include <iostream>
#include <memory>
#include "rclcpp/rclcpp.hpp"
#include <geometry_msgs/msg/pose.hpp>
#include <Eigen/Dense>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <open3d/Open3D.h>
#include <sensor_msgs/point_cloud2_iterator.hpp>

using std::placeholders::_1;
using namespace open3d;
using namespace Eigen;
using namespace std::chrono_literals;
using namespace open3d::geometry;
using namespace open3d::pipelines::registration;
using Eigen::Vector3d;
using Eigen::VectorXd;
using Eigen::Matrix4d;

Eigen::Matrix4d PoseToEigenMatrix(const geometry_msgs::msg::Pose & pose)
{
    Eigen::Quaterniond q(pose.orientation.w,
                         pose.orientation.x,
                         pose.orientation.y,
                         pose.orientation.z);

    Eigen::Matrix3d rotation = q.toRotationMatrix();

    Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
    transform.block<3,3>(0,0) = rotation;
    transform(0,3) = pose.position.x;
    transform(1,3) = pose.position.y;
    transform(2,3) = pose.position.z;

    return transform;
}

void parallelpointcloud(open3d::geometry::PointCloud &cloud, Eigen::Matrix<float, 3, 1> parallel_vector)
{
    Eigen::Vector3d translation(
        static_cast<double>(parallel_vector(0)),
        static_cast<double>(parallel_vector(1)),
        static_cast<double>(parallel_vector(2))
    );

    cloud.Translate(translation);
}

void RotatePointCloud(open3d::geometry::PointCloud &cloud, Eigen::Matrix<int, 3, 1> rotation_degree, Eigen::Vector3d coordinate)
{
    // ラジアン変換
    Eigen::Matrix<double, 3, 1> rotation_radians = rotation_degree.cast<double>() * M_PI / 180.0;

    // Z軸回転（例）
    Eigen::Matrix3d R;
    Eigen::Matrix3d R_x = Eigen::AngleAxisd(rotation_radians(0), Eigen::Vector3d::UnitX()).toRotationMatrix();
    Eigen::Matrix3d R_y = Eigen::AngleAxisd(rotation_radians(1), Eigen::Vector3d::UnitY()).toRotationMatrix();
    Eigen::Matrix3d R_z = Eigen::AngleAxisd(rotation_radians(2), Eigen::Vector3d::UnitZ()).toRotationMatrix();

    R = R_z * R_y * R_x;
    // 特定の座標基準で回転
    cloud.Rotate(R, coordinate);
}

open3d::geometry::PointCloud parallelpointcloud_trial(open3d::geometry::PointCloud &cloud, Eigen::Matrix<float, 3, 1> parallel_vector)
{
    open3d::geometry::PointCloud cloud_copy = cloud;

    Eigen::Vector3d translation(
        static_cast<double>(parallel_vector(0)),
        static_cast<double>(parallel_vector(1)),
        static_cast<double>(parallel_vector(2))
    );

    cloud_copy.Translate(translation);

    return cloud_copy;
}

open3d::geometry::PointCloud RotatePointCloud_trial(open3d::geometry::PointCloud &cloud, Eigen::Matrix<int, 3, 1> rotation_degree, Eigen::Vector3d coordinate)
{
    // ラジアン変換
    Eigen::Matrix<double, 3, 1> rotation_radians = rotation_degree.cast<double>() * M_PI / 180.0;
    open3d::geometry::PointCloud cloud_copy = cloud;

    // Z軸回転（例）
    Eigen::Matrix3d R;
    Eigen::Matrix3d R_x = Eigen::AngleAxisd(rotation_radians(0), Eigen::Vector3d::UnitX()).toRotationMatrix();
    Eigen::Matrix3d R_y = Eigen::AngleAxisd(rotation_radians(1), Eigen::Vector3d::UnitY()).toRotationMatrix();
    Eigen::Matrix3d R_z = Eigen::AngleAxisd(rotation_radians(2), Eigen::Vector3d::UnitZ()).toRotationMatrix();

    R = R_z * R_y * R_x;
    // 特定の座標基準で回転
    cloud_copy.Rotate(R, coordinate);

    return cloud_copy;
}

std::shared_ptr<open3d::geometry::PointCloud> TransformPointCloudByPose(const open3d::geometry::PointCloud& input_cloud, const geometry_msgs::msg::Pose & pose)
{
    Eigen::Matrix4d transform = PoseToEigenMatrix(pose);

    // 点群をコピーして変換を適用
    auto transformed_cloud = std::make_shared<open3d::geometry::PointCloud>(input_cloud);
    transformed_cloud->Transform(transform);

    return transformed_cloud;
}

sensor_msgs::msg::PointCloud2 ConvertOpen3DToROS2(const std::shared_ptr<open3d::geometry::PointCloud>& cloud)
{
    sensor_msgs::msg::PointCloud2 msg;

    // 点の数
    size_t num_points = cloud->points_.size();

    msg.height = 1;
    msg.width = static_cast<uint32_t>(num_points);
    msg.is_bigendian = false;
    msg.is_dense = true;

    // フィールドの設定 (x, y, z float32 それぞれ4byte)
    sensor_msgs::PointCloud2Modifier modifier(msg);
    modifier.setPointCloud2FieldsByString(1, "xyz");
    modifier.resize(num_points);

    // イテレータで書き込み
    sensor_msgs::PointCloud2Iterator<float> iter_x(msg, "x");
    sensor_msgs::PointCloud2Iterator<float> iter_y(msg, "y");
    sensor_msgs::PointCloud2Iterator<float> iter_z(msg, "z");

    for (size_t i = 0; i < num_points; ++i, ++iter_x, ++iter_y, ++iter_z)
    {
        *iter_x = static_cast<float>(cloud->points_[i].x());
        *iter_y = static_cast<float>(cloud->points_[i].y());
        *iter_z = static_cast<float>(cloud->points_[i].z());
    }

    return msg;
}

class CADconfimation : public rclcpp::Node 
{
    public:
        open3d::geometry::PointCloud cad_cloud_;
        std::shared_ptr<open3d::geometry::PointCloud> transformed_cad_cloud_;
        sensor_msgs::msg::PointCloud2 cad_point_cloud_;

        CADconfimation() : Node("CAD_data_confimation")
        {
            declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/finger_pp_t_A.STL");
            get_parameter("cad_path", cad_path_);
            
            // STL → 点群に変換
            auto mesh = *open3d::io::CreateMeshFromFile(cad_path_);
            cad_cloud_ = *(mesh.SamplePointsUniformly(10000));
            for (auto& pt : cad_cloud_.points_) 
            {
                pt /= 100.0;  // 1/1000スケールダウン
            }

            /*
            // float 並行変換
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << 0.10, 0.19, -0.16;
            // 0.10, -0.18, 0.09;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 90, 270, 0;
            // 270, 90, 0;

            Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
            RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
            parallelpointcloud(cad_cloud_, parallel_vec);
            */
            
            point_publisher_ =
                this->create_publisher<sensor_msgs::msg::PointCloud2>("/CAD_confimation", 10);
            timer_ = this->create_wall_timer(
                100ms, std::bind(&CADconfimation::timer_callback, this));
        }
    private:
        std::string cad_path_;

        void timer_callback()
        {
            // float 並行変換
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << -0.08, -0.43, 0.09;
            // 0.10, -0.18, 0.09;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 90, 180, 180;
            // 270, 90, 0;

            Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
            open3d::geometry::PointCloud rotate_cloud;
            open3d::geometry::PointCloud parallel_cloud;
            rotate_cloud = RotatePointCloud_trial(cad_cloud_, rotation_vec, rotation_center);
            parallel_cloud = parallelpointcloud_trial(rotate_cloud, parallel_vec);

            std::shared_ptr<open3d::geometry::PointCloud> transformed_cad_cloud_ = std::make_shared<open3d::geometry::PointCloud>(parallel_cloud);
            // transformed_cad_cloud_ = TransformPointCloudByPose(cad_cloud_, pose);
            cad_point_cloud_ = ConvertOpen3DToROS2(transformed_cad_cloud_);

            cad_point_cloud_.header.frame_id = "camera_link";
            cad_point_cloud_.header.stamp = this->now();

            point_publisher_->publish(cad_point_cloud_);

            std::cout << std::flush;
        }

        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_;
        rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) 
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<CADconfimation>());
  rclcpp::shutdown();
  return 0;
}