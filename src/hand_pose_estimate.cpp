#include <iomanip>
#include <iostream>
#include <memory>
#include "rclcpp/rclcpp.hpp"
#include "my_dynamixel_controller/msg/aruco_pose_array.hpp"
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
using Eigen::MatrixXd;

open3d::geometry::PointCloud parallelpointcloud(open3d::geometry::PointCloud &cloud, Eigen::Matrix<float, 3, 1> parallel_vector)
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

open3d::geometry::PointCloud RotatePointCloud(open3d::geometry::PointCloud &cloud, Eigen::Matrix<int, 3, 1> rotation_degree, Eigen::Vector3d coordinate)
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

// open3d::geometry::PointCloud を Pose によって移動・回転させる関数
std::shared_ptr<open3d::geometry::PointCloud> TransformPointCloudByPose(const open3d::geometry::PointCloud& input_cloud, const geometry_msgs::msg::Pose & pose)
{
    Eigen::Matrix4d transform = PoseToEigenMatrix(pose);

    // 点群をコピーして変換を適用
    auto transformed_cloud = std::make_shared<open3d::geometry::PointCloud>(input_cloud);
    transformed_cloud->Transform(transform);

    return transformed_cloud;
}

static void printPose(const geometry_msgs::msg::Pose &p)
{
  std::cout << "  position:    "
            << std::fixed << std::setprecision(3)
            << "x=" << p.position.x << " "
            << "y=" << p.position.y << " "
            << "z=" << p.position.z << "\n";
  std::cout << "  orientation: "
            << std::fixed << std::setprecision(3)
            << "x=" << p.orientation.x << " "
            << "y=" << p.orientation.y << " "
            << "z=" << p.orientation.z << " "
            << "w=" << p.orientation.w << "\n";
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

class ArucoPoseSub : public rclcpp::Node {
public:
    open3d::geometry::PointCloud cad_cloud_;
    open3d::geometry::PointCloud cad_cloud_1_;
    std::shared_ptr<open3d::geometry::PointCloud> transformed_cad_cloud_;
    sensor_msgs::msg::PointCloud2 cad_point_cloud_;
    std::vector<std::shared_ptr<open3d::geometry::PointCloud>> publish_clouds;

    ArucoPoseSub() : Node("aruco_pose_sub")
    {
        declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/finger_pp_t_A.STL");
        get_parameter("cad_path", cad_path_);

        declare_parameter<std::string>("cad_path_1", "/home/umelab2720/CAD_data/finger_pp_t_B.STL");
        get_parameter("cad_path_1", cad_path_1_);
        
        // STL → 点群に変換
        auto mesh = *open3d::io::CreateMeshFromFile(cad_path_);
        cad_cloud_ = *(mesh.SamplePointsUniformly(10000));
        for (auto& pt : cad_cloud_.points_) 
        {
            pt /= 100.0;  // 1/1000スケールダウン
        }

        auto mesh_1 = *open3d::io::CreateMeshFromFile(cad_path_1_);
        cad_cloud_1_ = *(mesh_1.SamplePointsUniformly(10000));
        for (auto& pt_1 : cad_cloud_1_.points_) 
        {
            pt_1 /= 100.0;  // 1/1000スケールダウン
        }
        
        sub_ = this->create_subscription<my_dynamixel_controller::msg::ArucoPoseArray>(
            "aruco_poses", 10, std::bind(&ArucoPoseSub::callback, this, std::placeholders::_1));
        point_publisher_ =
            this->create_publisher<sensor_msgs::msg::PointCloud2>("/hand_position", 10);
    }
    private:
    std::string cad_path_;
    std::string cad_path_1_;
    
    void callback(const my_dynamixel_controller::msg::ArucoPoseArray::SharedPtr msg) 
    {
        publish_clouds.clear();

        if (msg->poses.empty())
        {
            std::cout << "[ArucoPoseArray] poses: 0\n";
            return;
        }
        std::cout << "[ArucoPoseArray] poses: " << msg->poses.size() << "\n";

        int n_1 = 0, n_2 = 0, n_3 = 0, n_4 = 0, n_5 = 0, n_6 = 0;

        for (size_t i = 0; i < msg->poses.size(); ++i)
        {
            const auto &ap = msg->poses[i];
            std::cout << "- id: " << ap.id << "\n";
            printPose(ap.pose);

            if (ap.id == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.08, -0.43, 0.09;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 180, 180;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);

                n_1 = 1;
            }

            else if (ap.id == 1 && n_1 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.08, 0.30, -0.21;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 270, 180, 180;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);
            }

            else if (ap.id == 2)
            {
                std::cout << "処理 : " << i << "\n";
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.10, 0.19, -0.16;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 270, 0;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);

                n_2 = 1;
            }

            else if (ap.id == 3 && n_3 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.11, 0.25, -0.16;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 270, 0;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);
            }

            else if (ap.id == 4)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.10, -0.19, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 180;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);

                n_3 = 1;
            }

            else if (ap.id == 5 && n_2 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.09, 0.20, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 0;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);
            }

            else if (ap.id == 6)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.08, -0.26, 0.026;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 180, 180;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);

                n_4 = 1;
            }
            
            else if (ap.id == 8)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.125, -0.316, -0.16;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 270, 180;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);

                n_5 = 1;
            }

            else if (ap.id == 9  && n_5 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.13, 0.3, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 0;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);
            }

            else if (ap.id == 10)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.125, -0.316, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 180;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);

                n_6 = 1;
            }

            else if (ap.id == 11 && n_6 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.13, -0.3, 0.16;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 270, 270, 0;

                Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                open3d::geometry::PointCloud rotate_cloud;
                open3d::geometry::PointCloud parallel_cloud;
                rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
                parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);
                
                transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
                publish_clouds.push_back(transformed_cad_cloud_);
            }

            // ID : 10
            // 並進 0.125, -0.316, 0.0;
            // 回転 90, 90, 180;

            // ID : 8
            // -0.125, -0.316, -0.16;
            // 90, 270, 180;

        }

        auto merged_cloud = std::make_shared<open3d::geometry::PointCloud>();
        for (const auto& c : publish_clouds)
        {
            *merged_cloud += *c;
        }

        cad_point_cloud_ = ConvertOpen3DToROS2(merged_cloud);

        cad_point_cloud_.header.frame_id = "camera_link";
        cad_point_cloud_.header.stamp = this->now();

        point_publisher_->publish(cad_point_cloud_);

        std::cout << std::flush;
    }

    rclcpp::Subscription<my_dynamixel_controller::msg::ArucoPoseArray>::SharedPtr sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_;
};

int main(int argc, char** argv) 
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ArucoPoseSub>());
  rclcpp::shutdown();
  return 0;
}