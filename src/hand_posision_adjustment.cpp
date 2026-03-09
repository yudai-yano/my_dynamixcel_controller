#include <iomanip>
#include <iostream>
#include <memory>
#include <cmath>
#include "rclcpp/rclcpp.hpp"
#include <geometry_msgs/msg/pose.hpp>
#include <Eigen/Dense>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <open3d/Open3D.h>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp> // ROSとEigenの変換に便利
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>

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

//==============================================================================
// EKF計算ロジック
//==============================================================================

// 状態ベクトル (13次元) を管理しやすくするための構造体
struct State
{
    Eigen::Vector3d position;
    Eigen::Quaterniond orientation;
    Eigen::Vector3d linear_velocity;
    Eigen::Vector3d angular_velocity;

    Eigen::VectorXd toVector() const {
        Eigen::VectorXd vec(13);
        vec.segment<3>(0) = position;
        vec.segment<4>(3) = orientation.coeffs(); // [x, y, z, w]
        vec.segment<3>(7) = linear_velocity;
        vec.segment<3>(10) = angular_velocity;
        return vec;
    }

    void fromVector(const Eigen::VectorXd& vec) {
        position = vec.segment<3>(0);
        orientation = Eigen::Quaterniond(vec(6), vec(3), vec(4), vec(5)); // w, x, y, z
        orientation.normalize();
        linear_velocity = vec.segment<3>(7);
        angular_velocity = vec.segment<3>(10);
    }
};

class ObjectEKF
{
    public:
        ObjectEKF() {
            x = Eigen::VectorXd::Zero(13);
            P = Eigen::MatrixXd::Identity(13, 13) * 1e3;
            Q = Eigen::MatrixXd::Identity(13, 13) * 0.01;
            Q.block<7,7>(0,0).setZero();
            R_transform = Eigen::MatrixXd::Identity(6, 6);
            R_transform.block<3,3>(0,0) *= 0.1;
            R_transform.block<3,3>(3,3) *= 0.05;
            R_distance = Eigen::MatrixXd::Identity(1, 1) * 0.2;
        }

        void init(const State& initialState) {
            x = initialState.toVector();
            P = Eigen::MatrixXd::Identity(13, 13) * 0.1;
        }

        State getState() const {
            State s;
            s.fromVector(x);
            return s;
        }

        void predict(double dt) {
            State current_s; current_s.fromVector(x);
            State next_s;

            next_s.position = current_s.position + current_s.linear_velocity * dt;
            double angle = current_s.angular_velocity.norm() * dt;
            if (angle > 1e-9) {
                Eigen::Vector3d axis = current_s.angular_velocity.normalized();
                next_s.orientation = current_s.orientation * Eigen::Quaterniond(Eigen::AngleAxisd(angle, axis));
            } else {
                next_s.orientation = current_s.orientation;
            }
            next_s.linear_velocity = current_s.linear_velocity;
            next_s.angular_velocity = current_s.angular_velocity;
            x = next_s.toVector();

            Eigen::MatrixXd F = Eigen::MatrixXd::Identity(13, 13);
            F.block<3, 3>(0, 7) = Eigen::Matrix3d::Identity() * dt;
            P = F * P * F.transpose() + Q;
        }

        void updateWithTransform(const Eigen::Matrix4d& z_transform) {
            State current_s = getState();
            Eigen::Isometry3d h_x_isometry = Eigen::Isometry3d::Identity();
            h_x_isometry.translate(current_s.position);
            h_x_isometry.rotate(current_s.orientation);
            Eigen::Matrix4d h_x_matrix = h_x_isometry.matrix();

            Eigen::Matrix4d error_matrix = z_transform * h_x_matrix.inverse();
            Eigen::VectorXd y(6);
            y.head<3>() = error_matrix.block<3, 1>(0, 3);
            Eigen::AngleAxisd angle_axis(error_matrix.block<3, 3>(0, 0));
            y.tail<3>() = angle_axis.axis() * angle_axis.angle();

            Eigen::MatrixXd H = Eigen::MatrixXd::Zero(6, 13);
            H.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
            H.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity();

            Eigen::MatrixXd S = H * P * H.transpose() + R_transform;
            Eigen::MatrixXd K = P * H.transpose() * S.inverse();
            x = x + K * y;
            P = (Eigen::MatrixXd::Identity(13, 13) - K * H) * P;
        }

        void updateWithDistance(double z_distance, const Eigen::Vector3d& other_part_position) {
            State current_s = getState();
            double h_x = (current_s.position - other_part_position).norm();
            Eigen::VectorXd y(1); y(0) = z_distance - h_x;

            Eigen::MatrixXd H = Eigen::MatrixXd::Zero(1, 13);
            Eigen::Vector3d diff = current_s.position - other_part_position;
            if (diff.norm() > 1e-9) {
                H.block<1, 3>(0, 0) = diff.normalized().transpose();
            }

            Eigen::MatrixXd S = H * P * H.transpose() + R_distance;
            Eigen::MatrixXd K = P * H.transpose() * S.inverse();
            x = x + K * y;
            P = (Eigen::MatrixXd::Identity(13, 13) - K * H) * P;
        }

    private:
        Eigen::VectorXd x;
        Eigen::MatrixXd P;
        Eigen::MatrixXd Q, R_transform, R_distance;
};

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

    // 回転を合成して一つの回転(クォータニオン)にします
    // ⚠️ 回転を掛ける順番は重要です。ここでは一般的な Z -> Y -> X の順で合成します
    Eigen::Quaternionf rotation_q = rot_z * rot_y * rot_x;

    // 4x4の変換行列 M1 を作成します
    Eigen::Affine3f M1 = Eigen::Affine3f::Identity();

    // 次に並行移動を適用します
    M1.translate(parallel_vec);

    // まず回転を適用します
    M1.rotate(rotation_q);

    return M1;
}

Eigen::Affine3f poseToAffine(const geometry_msgs::msg::Pose& pose)
{
    // 1. 姿勢(orientation)をEigenのクォータニオンに変換
    // ROSのPoseの各要素はdouble型なので、float型にキャスト(変換)します
    Eigen::Quaternionf rotation_q;
    rotation_q.x() = static_cast<float>(pose.orientation.x);
    rotation_q.y() = static_cast<float>(pose.orientation.y);
    rotation_q.z() = static_cast<float>(pose.orientation.z);
    rotation_q.w() = static_cast<float>(pose.orientation.w);
    rotation_q.normalize(); // 念のため正規化して純粋な回転を保証

    // 2. 位置(position)をEigenのベクトルに変換
    Eigen::Vector3f translation_vec(
        static_cast<float>(pose.position.x),
        static_cast<float>(pose.position.y),
        static_cast<float>(pose.position.z)
    );

    // 3. 回転と移動を組み合わせてアフィン変換行列を作成
    Eigen::Affine3f M2 = Eigen::Affine3f::Identity();

    // M2.rotate(rotation_q);

    M2.translate(translation_vec);
    M2.rotate(rotation_q);

    return M2;
}

inline VectorXd poseToVectorXd(const geometry_msgs::msg::Pose& pose) {
    VectorXd z(7);
    z << pose.position.x,
         pose.position.y,
         pose.position.z,
         pose.orientation.x,
         pose.orientation.y,
         pose.orientation.z,
         pose.orientation.w;
    return z;
}

geometry_msgs::msg::Pose vecToPose(const Eigen::Matrix<float, 3, 1>& translation,
                                   const Eigen::Matrix<int, 3, 1>& rpy_deg)
{
    geometry_msgs::msg::Pose pose;

    // --- 並進 ---
    pose.position.x = translation.x();
    pose.position.y = translation.y();
    pose.position.z = translation.z();

    // --- 回転(度 → ラジアンに変換) ---
    Eigen::Vector3f rpy_rad;
    rpy_rad[0] = static_cast<float>(rpy_deg[0]) * static_cast<float>(M_PI / 180.0);
    rpy_rad[1] = static_cast<float>(rpy_deg[1]) * static_cast<float>(M_PI / 180.0);
    rpy_rad[2] = static_cast<float>(rpy_deg[2]) * static_cast<float>(M_PI / 180.0);

    Eigen::Matrix3f R;
    R = Eigen::AngleAxisf(rpy_rad[0], Eigen::Vector3f::UnitX()) *
        Eigen::AngleAxisf(rpy_rad[1], Eigen::Vector3f::UnitY()) *
        Eigen::AngleAxisf(rpy_rad[2], Eigen::Vector3f::UnitZ());

    Eigen::Quaternionf q(R);

    // --- クォータニオン ---
    pose.orientation.x = q.x();
    pose.orientation.y = q.y();
    pose.orientation.z = q.z();
    pose.orientation.w = q.w();

    return pose;
}

// ------------------------------------------------------------------------------------------------------------
// pose同士の足し算
Eigen::Matrix4f poseToMatrix(const geometry_msgs::msg::Pose& p) {
    Eigen::Quaternionf q(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z);
    Eigen::Vector3f t(p.position.x, p.position.y, p.position.z);

    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    T.block<3,3>(0,0) = q.normalized().toRotationMatrix();
    T.block<3,1>(0,3) = t;
    return T;
}

// 変換行列 → Pose
geometry_msgs::msg::Pose matrixToPose(const Eigen::Matrix4f& T) {
    geometry_msgs::msg::Pose p;
    Eigen::Matrix3f R = T.block<3,3>(0,0);
    Eigen::Quaternionf q(R);
    p.orientation.w = q.w();
    p.orientation.x = q.x();
    p.orientation.y = q.y();
    p.orientation.z = q.z();
    p.position.x = T(0,3);
    p.position.y = T(1,3);
    p.position.z = T(2,3);
    return p;
}

// Pose 同士の合成
geometry_msgs::msg::Pose composePose(const geometry_msgs::msg::Pose& a,
                                     const geometry_msgs::msg::Pose& b) {
    Eigen::Matrix4f Ta = poseToMatrix(a);
    Eigen::Matrix4f Tb = poseToMatrix(b);
    Eigen::Matrix4f T_total = Ta * Tb; // 行列積で変換を合成
    return matrixToPose(T_total);
}
// --------------------------------------------------------------------------------------------------------

// カルマンフィルタ構造体
struct KalmanFilter7D {
    VectorXd x; // 状態ベクトル [tx, ty, tz, qx, qy, qz, qw]
    MatrixXd P, F, H, Q, R;

    KalmanFilter7D() {
        x = VectorXd::Zero(7);
        P = MatrixXd::Identity(7,7);
        F = MatrixXd::Identity(7,7);
        H = MatrixXd::Identity(7,7);
        // 大きくするとガタガタ、小さくするとなめらか
        Q = 0.05 * MatrixXd::Identity(7,7);
        // 大きくすると観測に依存、小さくすると予想に依存
        R = 0.20 * MatrixXd::Identity(7,7);
    }

    VectorXd update(const VectorXd& z, double dt=0.1) {
        // 予測
        x = F * x;
        P = F * P * F.transpose() + Q;

        // 観測更新
        VectorXd y = z - H * x;
        MatrixXd S = H * P * H.transpose() + R;
        MatrixXd K = P * H.transpose() * S.inverse();

        x = x + K * y;
        P = (MatrixXd::Identity(7,7) - K * H) * P;

        // 正規化してクォータニオンの一貫性を保つ
        Eigen::Quaterniond q(x(6), x(3), x(4), x(5)); // (w, x, y, z)
        q.normalize();
        x(3) = q.x();
        x(4) = q.y();
        x(5) = q.z();
        x(6) = q.w();

        return x;
    }
};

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
        
        point_publisher_ =
            this->create_publisher<sensor_msgs::msg::PointCloud2>("/theory/hand_position", 10);
        timer_ = this->create_wall_timer(
            100ms, std::bind(&ArucoPoseSub::callback, this));
    }
    private:
    std::string cad_path_;
    std::string cad_path_1_;
    
    void callback() 
    {
        publish_clouds.clear();

        // int n_1 = 0, n_2 = 0, n_3 = 0, n_4 = 0, n_5 = 0, n_6 = 0;
        
        /*
        ---------------------------------------------------------
        部品1つめ
        ---------------------------------------------------------
        */
        
        Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << 0.18, 0.45, 1.3;

        // int 回転変換
        Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 50, 0, 0;

        Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
        
        auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
        auto M1 = Matrix_computation(parallel_vec, rotation_vec);
        // auto M2 = poseToAffine(ap.pose);

        Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
        // Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
        
        // Eigen::Matrix4d M_total = M2_double * M1_double;
        pcd->Transform(M1_double);

        // n_1 = 1;

        // geometry_msgs::msg::Pose initial_pose = vecToPose(parallel_vec, rotation_vec);
        // geometry_msgs::msg::Pose result_pose = composePose(initial_pose, ap.pose);

        // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, out);
        // publish_clouds.push_back(std::make_shared<geometry::PointCloud>(parallel_cloud));

        open3d::geometry::PointCloud rotate_cloud;
        open3d::geometry::PointCloud parallel_cloud;
        rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
        parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);

        // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, out);
        publish_clouds.push_back(std::make_shared<geometry::PointCloud>(parallel_cloud));

        /*
        // Open3DからPCLへ
        pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud = convertOpen3DToPCL(pcd);

        // PCLからROSメッセージへ
        sensor_msgs::msg::PointCloud2 output_msg;
        pcl::toROSMsg(*pcl_cloud, output_msg);
        output_msg.header.frame_id = "camera_link";
        output_msg.header.stamp = this->now();

        publish_clouds->publish(output_msg);
        */
        
        /*
        ---------------------------------------------------------
        部品2つめ
        ---------------------------------------------------------
        */

        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << 0.18, 0.95, 1.35;

        // int 回転変換
        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 95, 0, 0;

        // Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
        
        // open3d::geometry::PointCloud rotate_cloud;
        // open3d::geometry::PointCloud parallel_cloud;
        rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
        parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);

        // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, out);
        publish_clouds.push_back(std::make_shared<geometry::PointCloud>(parallel_cloud));

        /*
        ---------------------------------------------------------
        部品3つめ
        ---------------------------------------------------------
        */

        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << -0.5, 0.5, 2.55;
        // parallel_vec << -0.5, 0.5, 0;

        // int 回転変換
        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 90, 90, 30;

        // Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
        
        // open3d::geometry::PointCloud rotate_cloud;
        // open3d::geometry::PointCloud parallel_cloud;
        rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
        parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);

        // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, out);
        publish_clouds.push_back(std::make_shared<geometry::PointCloud>(parallel_cloud));

        /*
        ---------------------------------------------------------
        部品4つめ
        ---------------------------------------------------------
        */

        // これは大丈夫
        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << -0.38, 0.95, 2.57;

        // int 回転変換
        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 90, 90, -12;

        // Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
        
        // open3d::geometry::PointCloud rotate_cloud;
        // open3d::geometry::PointCloud parallel_cloud;
        rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
        parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);

        // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
        publish_clouds.push_back(std::make_shared<geometry::PointCloud>(parallel_cloud));

        /*
        ---------------------------------------------------------
        部品5つめ
        ---------------------------------------------------------
        */

        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << 0.95, 0.4, 2.4;

        // int 回転変換
        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 90, -88, -35;

        // Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
        
        // open3d::geometry::PointCloud rotate_cloud;
        // open3d::geometry::PointCloud parallel_cloud;
        rotate_cloud = RotatePointCloud(cad_cloud_, rotation_vec, rotation_center);
        parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);

        // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
        publish_clouds.push_back(std::make_shared<geometry::PointCloud>(parallel_cloud));

        /*
        ---------------------------------------------------------
        部品6つめ
        ---------------------------------------------------------
        */

        // これは大丈夫
        // Eigen::Matrix<float, 3, 1> parallel_vec;
        parallel_vec << 0.8, 0.8, 2.4;

        // int 回転変換
        // Eigen::Matrix<int, 3, 1> rotation_vec;
        rotation_vec << 90, -88, 20;

        // Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
        
        // open3d::geometry::PointCloud rotate_cloud;
        // open3d::geometry::PointCloud parallel_cloud;
        rotate_cloud = RotatePointCloud(cad_cloud_1_, rotation_vec, rotation_center);
        parallel_cloud = parallelpointcloud(rotate_cloud, parallel_vec);

        // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, ap.pose);
        publish_clouds.push_back(std::make_shared<geometry::PointCloud>(parallel_cloud));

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

    // rclcpp::Subscription<my_dynamixel_controller::msg::ArucoPoseArray>::SharedPtr sub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) 
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<ArucoPoseSub>());
  rclcpp::shutdown();
  return 0;
}