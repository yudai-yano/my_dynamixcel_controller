#include <iomanip>
#include <iostream>
#include <memory>
#include <cmath>
#include "rclcpp/rclcpp.hpp"
#include "my_dynamixel_controller/msg/aruco_pose_array.hpp"
#include <geometry_msgs/msg/pose.hpp>
#include <Eigen/Dense>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <open3d/Open3D.h>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2_eigen/tf2_eigen.hpp> // ROSとEigenの変換に便利
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <Eigen/Core>
#include <Eigen/Geometry>

// M_PI (円周率) を使うため
#define _USE_MATH_DEFINES
#include <math.h>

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
    VectorXd x; 
    MatrixXd P, F, H, Q, R;
    
    bool is_initialized = false;
    
    // ▼▼▼ 設定値 ▼▼▼
    double position_threshold = 0.2; // 位置の閾値 (メートル)
    double angle_threshold = 25.0 * (M_PI / 180.0); // 角度の閾値 (ラジアン)
    
    // ★追加: 連続外れ値対策用の変数
    int outlier_count = 0;         // 現在連続して外れ値が出ている回数
    int max_outlier_count = 5;    // 何回連続したら「本当の移動」とみなしてリセットするか
    // ▲▲▲ 設定値 ▲▲▲

    KalmanFilter7D() {
        x = VectorXd::Zero(7);
        P = MatrixXd::Identity(7, 7);
        F = MatrixXd::Identity(7, 7);
        H = MatrixXd::Identity(7, 7);
        Q = 0.05 * MatrixXd::Identity(7, 7);
        R = 0.20 * MatrixXd::Identity(7, 7);
    }

    VectorXd update(const Eigen::Matrix4d& M_z, double dt = 0.1) {
        
        // --- 1. 観測値 z の作成 ---
        VectorXd z = VectorXd::Zero(7);
        
        // 位置
        z(0) = M_z(0, 3);
        z(1) = M_z(1, 3);
        z(2) = M_z(2, 3);

        // 回転 (クォータニオン)
        Eigen::Matrix3d R_z = M_z.block<3, 3>(0, 0);
        Eigen::Quaterniond q_z(R_z);
        q_z.normalize();
        z(3) = q_z.x();
        z(4) = q_z.y();
        z(5) = q_z.z();
        z(6) = q_z.w();

        // --- 初期化処理 ---
        if (!is_initialized) {
            x = z;
            is_initialized = true; 
            return x;
        }

        // ▼▼▼ 2. 外れ値判定ロジック (カウンタ機能付き) ▼▼▼
        
        // 距離計算
        double dist_pos = (x.head(3) - z.head(3)).norm();

        Eigen::Quaterniond q_x(x(6), x(3), x(4), x(5)); 
        double dot = std::abs(q_x.dot(q_z));
        if (dot > 1.0) dot = 1.0;
        double dist_angle = 2.0 * std::acos(dot);

        // 判定: 位置が遠い OR 角度が大きくズレている場合
        if (dist_pos > position_threshold || dist_angle > angle_threshold) {
            
            // ★カウントアップ
            outlier_count++;

            // ★もし連続回数が限界を超えたら -> 強制リセット (ワープ)
            if (outlier_count > max_outlier_count) {
                std::cout << "[Kalman] Outliers persisted for " << max_outlier_count 
                          << " frames. FORCING RESET to new position." << std::endl;
                
                x = z; // 現在値を観測値で上書き
                P = MatrixXd::Identity(7, 7); // 共分散行列もリセットして初期状態に戻す
                outlier_count = 0; // カウンタを戻す
                
                return x;
            }

            // まだ限界を超えていないなら -> 無視して予測のみ
            std::cout << "[Kalman] Jump detected! (" << outlier_count << "/" << max_outlier_count << ") " 
                      << "Ignoring measurement." << std::endl;

            x = F * x; 
            P = F * P * F.transpose() + Q;
            return x;
        }
        else {
            // ★正常な値が来た場合 -> カウンタをリセット
            outlier_count = 0;
        }
        // ▲▲▲ 判定ロジックここまで ▲▲▲

        // --- 3. 更新処理 (正常時) ---
        x = F * x;
        P = F * P * F.transpose() + Q;

        VectorXd y = z - H * x;
        MatrixXd S = H * P * H.transpose() + R;
        MatrixXd K = P * H.transpose() * S.inverse();

        x = x + K * y;
        P = (MatrixXd::Identity(7, 7) - K * H) * P;

        Eigen::Quaterniond q(x(6), x(3), x(4), x(5));
        q.normalize();
        x(3) = q.x(); x(4) = q.y(); x(5) = q.z(); x(6) = q.w();

        return x;
    }

    VectorXd predictOnly(double dt = 0.1) {
        // 予測ステップのみ実行 (F=Iなのでxは不変、誤差Pのみ増大)
        x = F * x;
        P = F * P * F.transpose() + Q;

        // クォータニオンの正規化（一貫性維持）
        Eigen::Quaterniond q(x(6), x(3), x(4), x(5));
        q.normalize();
        x(3) = q.x(); x(4) = q.y(); x(5) = q.z(); x(6) = q.w();

        return x;
    }
};

Eigen::Matrix4d stateVectorToMatrix4d(const VectorXd& state) {
    if (state.size() != 7) {
        throw std::runtime_error("State vector must have 7 elements.");
    }

    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();

    // 1. 並進部分
    T(0, 3) = state(0); // tx
    T(1, 3) = state(1); // ty
    T(2, 3) = state(2); // tz

    // 2. 回転部分 (Quaternion -> Matrix3d)
    Eigen::Quaterniond q;
    q.x() = state(3);
    q.y() = state(4);
    q.z() = state(5);
    q.w() = state(6);
    
    // q.normalize(); // (フィルタ内で正規化済みのはず)
    
    T.block<3, 3>(0, 0) = q.toRotationMatrix();

    return T;
}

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

/**
 * @brief 2つの同次変換行列間の並進誤差ベクトル（x, y, z）を計算する
 * @param T_ground_truth 真値 (4x4)
 * @param T_estimated 推定値 (4x4)
 * @return Eigen::Vector3d (err_x, err_y, err_z)
 */
Eigen::Vector3d calculate_translational_error_vector(
    const Eigen::Matrix4d& T_ground_truth,
    const Eigen::Matrix4d& T_estimated) 
{
    // 1. 相対誤差行列 T_err = T_gt.inverse() * T_est を計算
    Eigen::Matrix4d T_err = T_ground_truth.inverse() * T_estimated;

    // 2. 並進ベクトル t_err (x, y, z) を抽出
    Eigen::Vector3d t_err = T_err.block<3, 1>(0, 3);

    return t_err;
}

/**
 * @brief 2つの同次変換行列間の回転誤差ベクトル（ZYXオイラー角）を計算する
 * @param T_ground_truth 真値 (4x4)
 * @param T_estimated 推定値 (4x4)
 * @return Eigen::Vector3d (yaw, pitch, roll) [ラジアン単位]
 */
Eigen::Vector3d calculate_rotational_error_vector(
    const Eigen::Matrix4d& T_ground_truth,
    const Eigen::Matrix4d& T_estimated)
{
    // 1. 相対誤差行列 T_err を計算
    Eigen::Matrix4d T_err = T_ground_truth.inverse() * T_estimated;

    // 2. 回転行列 R_err (3x3) を抽出
    Eigen::Matrix3d R_err = T_err.block<3, 3>(0, 0);

    // 3. R_err から ZYX オイラー角を抽出
    // Eigen::Matrix3d::eulerAngles(int a0, int a1, int a2)
    // ZYX順 = 2, 1, 0
    Eigen::Vector3d euler_angles = R_err.eulerAngles(2, 1, 0);
    
    // eulerAngles() は (-PI, PI] の範囲で返す
    // [0] = Z軸 (Yaw), [1] = Y軸 (Pitch), [2] = X軸 (Roll)
    return euler_angles;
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
        // --- パラメータ取得 ---
        declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/finger_pp_t_A.STL");
        get_parameter("cad_path", cad_path_);

        declare_parameter<std::string>("cad_path_1", "/home/umelab2720/CAD_data/finger_pp_t_B.STL");
        get_parameter("cad_path_1", cad_path_1_);
        
        // --- CAD 1 (finger_pp_t_A) の処理 ---
        // メッシュをメンバ変数に読み込み
                auto mesh_ptr = open3d::io::CreateMeshFromFile(cad_path_);
        if (!mesh_ptr)
        {
            // 読み込み失敗時の処理（必要に応じてログ出力など）
            return; 
        }
        auto base_mesh = *mesh_ptr; // 基準となるメッシュの実体

        // 3. 中身を埋めるためのループ設定
        int total_points = 22000;       // 最終的に欲しい点の総数
        int layers = 10;                // 層の数（玉ねぎのように何層重ねるか）
        // int points_per_layer = total_points / layers; // 1層あたりの点数
        int points_per = total_points / (layers * (layers + 1)/2);

        for (int i = 0; i < layers; ++i)
        {
            // 1.0(表面) -> 0.9 -> ... -> 0.1 と縮小率を決める
            double layer_scale = 1.0 - (static_cast<double>(i) / layers);
            
            // 中心すぎて小さすぎる場合はスキップ（計算エラー防止）
            if (layer_scale <= 0.05) break; 

            // メッシュをコピーして、中心に向かって縮小
            auto temp_mesh = base_mesh; 
            temp_mesh.Scale(layer_scale, temp_mesh.GetCenter()); 

            int points_per_layer = points_per * (10 - i);
            // その縮小したメッシュから点をサンプリング
            auto layer_cloud = temp_mesh.SamplePointsUniformly(points_per_layer);

            // メインの cad_cloud_ に追加（結合）
            cad_cloud_.points_.insert(
                cad_cloud_.points_.end(),
                layer_cloud->points_.begin(),
                layer_cloud->points_.end()
            );
            
            // ※法線情報なども必要であればここで同様に insert してください
        }

        // 4. 最後にまとめてユニット変換（1/100スケールダウン）
        for (auto& pt : cad_cloud_.points_) 
        {
            pt /= 100.0;
        }

        auto mesh_ptr_1 = open3d::io::CreateMeshFromFile(cad_path_1_);
        if (!mesh_ptr_1)
        {
            // 読み込み失敗時の処理（必要に応じてログ出力など）
            return; 
        }
        auto base_mesh_1 = *mesh_ptr_1; // 基準となるメッシュの実体

        // 3. 中身を埋めるためのループ設定
        int total_points_1 = 10000;       // 最終的に欲しい点の総数
        int layers_1 = 10;                // 層の数（玉ねぎのように何層重ねるか）
        // int points_per_layer_1 = total_points_1 / layers_1; // 1層あたりの点数
        int points_per_1 = total_points / (layers * (layers + 1)/2);

        for (int i = 0; i < layers_1; ++i)
        {
            // 1.0(表面) -> 0.9 -> ... -> 0.1 と縮小率を決める
            double layer_scale_1 = 1.0 - (static_cast<double>(i) / layers_1);
            
            // 中心すぎて小さすぎる場合はスキップ（計算エラー防止）
            if (layer_scale_1 <= 0.05) break; 

            // メッシュをコピーして、中心に向かって縮小
            auto temp_mesh_1 = base_mesh_1; 
            temp_mesh_1.Scale(layer_scale_1, temp_mesh_1.GetCenter()); 

            int points_per_layer_1 = points_per_1 * (10 - i);
            // その縮小したメッシュから点をサンプリング
            auto layer_cloud_1 = temp_mesh_1.SamplePointsUniformly(points_per_layer_1);

            // メインの cad_cloud_ に追加（結合）
            cad_cloud_1_.points_.insert(
                cad_cloud_1_.points_.end(),
                layer_cloud_1->points_.begin(),
                layer_cloud_1->points_.end()
            );
            
            // ※法線情報なども必要であればここで同様に insert してください
        }

        // 4. 最後にまとめてユニット変換（1/100スケールダウン）
        for (auto& pt : cad_cloud_1_.points_) 
        {
            pt /= 100.0;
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

        Eigen::Matrix4d filtered_pose_matrix_1 = Eigen::Matrix4d::Zero();
        Eigen::Matrix4d filtered_pose_matrix_2 = Eigen::Matrix4d::Zero();
        Eigen::Matrix4d filtered_pose_matrix_3 = Eigen::Matrix4d::Zero();
        Eigen::Matrix4d filtered_pose_matrix_4 = Eigen::Matrix4d::Zero();
        Eigen::Matrix4d filtered_pose_matrix_5 = Eigen::Matrix4d::Zero();
        Eigen::Matrix4d filtered_pose_matrix_6 = Eigen::Matrix4d::Zero();

        pcl::PointCloud<pcl::PointXYZ>::Ptr combined_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();;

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

                // Eigen::Vector3d rotation_center(0.0, 0.0, 0.0);
                
                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total_1 = M2_double * M1_double;

                VectorXd filtered = kf_1_.update(M_total_1);
                filtered_pose_matrix_1 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_1);

                n_1 = 1;

                // geometry_msgs::msg::Pose initial_pose = vecToPose(parallel_vec, rotation_vec);
                // geometry_msgs::msg::Pose result_pose = composePose(initial_pose, ap.pose);

                /*
                // poseToVectorXd()
                VectorXd filtered = kf_1_.update(M_total_1);
                geometry_msgs::msg::Pose out;
                out.position.x = filtered(0);
                out.position.y = filtered(1);
                out.position.z = filtered(2);
                out.orientation.x = filtered(3);
                out.orientation.y = filtered(4);
                out.orientation.z = filtered(5);
                out.orientation.w = filtered(6);
                */

                // transformed_cad_cloud_ = TransformPointCloudByPose(parallel_cloud, out);
                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_1 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_1;
            }

            else if (ap.id == 1 && n_1 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.08, 0.45, -0.21;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 270, 180, 180;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total_1 = M2_double * M1_double;

                VectorXd filtered = kf_1_.update(M_total_1);
                filtered_pose_matrix_1 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_1);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_1 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_1;

                n_1 = 1;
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

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_2_.update(M_total);
                filtered_pose_matrix_2 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_2);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_2 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_2;

                n_2 = 1;
            }

            else if (ap.id == 3 && n_3 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.11, 0.25, -0.16;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 270, 0;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_3_.update(M_total);
                filtered_pose_matrix_3 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_3);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_3 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_3;

                n_3 = 1;
            }

            else if (ap.id == 4)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.10, -0.19, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 180;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_3_.update(M_total);
                filtered_pose_matrix_3 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_3);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_3 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_3;

                n_3 = 1;
            }

            else if (ap.id == 5 && n_2 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.09, 0.20, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 0;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_2_.update(M_total);
                filtered_pose_matrix_2 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_2);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_2 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_2;

                n_2 = 1;
            }

            else if (ap.id == 6)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.08, -0.26, 0.026;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 180, 180;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_4_.update(M_total);
                filtered_pose_matrix_4 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_4);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_4 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_4;

                n_4 = 1;
            }

            
            else if (ap.id == 7 && n_4 == 0)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.08, -0.225, -0.235;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 0, 180;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_4_.update(M_total);
                filtered_pose_matrix_4 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_4);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_4 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_4;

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

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();

                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_5_.update(M_total);
                filtered_pose_matrix_5 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_5);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_5 = convertOpen3DToPCL(pcd);
                
                *combined_cloud += *pcl_cloud_5;
                // std::cout << "OK" << std::endl;
                n_5 = 1;
            }

            else if (ap.id == 9  && n_5 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.13, 0.3, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 0;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_5_.update(M_total);
                filtered_pose_matrix_5 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_5);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_5 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_5;

                n_5 = 1;
            }

            else if (ap.id == 10)
            {
                // これは大丈夫
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << 0.125, -0.316, 0.0;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 90, 90, 180;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_6_.update(M_total);
                filtered_pose_matrix_6 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_6);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_6 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_6;

                n_6 = 1;
            }

            else if (ap.id == 11 && n_6 == 0)
            {
                Eigen::Matrix<float, 3, 1> parallel_vec;
                parallel_vec << -0.13, -0.3, -0.16;

                // int 回転変換
                Eigen::Matrix<int, 3, 1> rotation_vec;
                rotation_vec << 270, 270, 0;

                auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);
                auto M1 = Matrix_computation(parallel_vec, rotation_vec);
                auto M2 = poseToAffine(ap.pose);

                Eigen::Matrix4d M1_double = M1.matrix().cast<double>();
                Eigen::Matrix4d M2_double = M2.matrix().cast<double>();
                
                Eigen::Matrix4d M_total = M2_double * M1_double;

                VectorXd filtered = kf_6_.update(M_total);
                filtered_pose_matrix_6 = stateVectorToMatrix4d(filtered);

                pcd->Transform(filtered_pose_matrix_6);

                pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_6 = convertOpen3DToPCL(pcd);

                *combined_cloud += *pcl_cloud_6;

                n_6 = 1;
            }
        }

        /*
        if (n_1 == 0)
        {
            auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);

            // 観測がないので「予測値」だけで行列を作る
            VectorXd predicted = kf_1_.predictOnly(); 
            filtered_pose_matrix_1 = stateVectorToMatrix4d(predicted);

            pcd->Transform(filtered_pose_matrix_1);

            pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_1 = convertOpen3DToPCL(pcd);

            *combined_cloud += *pcl_cloud_1;
        }
        */

        if (n_2 == 0)
        {
            auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);

            // 観測がないので「予測値」だけで行列を作る
            VectorXd predicted = kf_2_.predictOnly(); 
            filtered_pose_matrix_2 = stateVectorToMatrix4d(predicted);

            pcd->Transform(filtered_pose_matrix_2);

            pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_2 = convertOpen3DToPCL(pcd);

            *combined_cloud += *pcl_cloud_2;
        }

        if (n_3 == 0)
        {
            auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_);

            // 観測がないので「予測値」だけで行列を作る
            VectorXd predicted = kf_3_.predictOnly(); 
            filtered_pose_matrix_3 = stateVectorToMatrix4d(predicted);

            pcd->Transform(filtered_pose_matrix_3);

            pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_3 = convertOpen3DToPCL(pcd);

            *combined_cloud += *pcl_cloud_3;
        }

        /*
        if (n_4 == 0)
        {
            auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);

            // 観測がないので「予測値」だけで行列を作る
            VectorXd predicted = kf_4_.predictOnly(); 
            filtered_pose_matrix_4 = stateVectorToMatrix4d(predicted);

            pcd->Transform(filtered_pose_matrix_4);

            pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_4 = convertOpen3DToPCL(pcd);

            *combined_cloud += *pcl_cloud_4;
        }
        */

        if (n_5 == 0)
        {
            auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);

            // 観測がないので「予測値」だけで行列を作る
            VectorXd predicted = kf_5_.predictOnly(); 
            filtered_pose_matrix_5 = stateVectorToMatrix4d(predicted);

            pcd->Transform(filtered_pose_matrix_5);

            pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_5 = convertOpen3DToPCL(pcd);

            *combined_cloud += *pcl_cloud_5;
        }

        if (n_6 == 0)
        {
            auto pcd = std::make_shared<open3d::geometry::PointCloud>(cad_cloud_1_);

            // 観測がないので「予測値」だけで行列を作る
            VectorXd predicted = kf_6_.predictOnly(); 
            filtered_pose_matrix_6 = stateVectorToMatrix4d(predicted);

            pcd->Transform(filtered_pose_matrix_6);

            pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud_6 = convertOpen3DToPCL(pcd);

            *combined_cloud += *pcl_cloud_6;
        }

        // PCLからROSメッセージへ
        sensor_msgs::msg::PointCloud2 output_msg;
        pcl::toROSMsg(*combined_cloud, output_msg);
        output_msg.header.frame_id = "camera_link";
        output_msg.header.stamp = this->now();

        point_publisher_->publish(output_msg);

        /*
        auto merged_cloud = std::make_shared<open3d::geometry::PointCloud>();
        for (const auto& c : publish_clouds)
        {
            *merged_cloud += *c;
        }

        cad_point_cloud_ = ConvertOpen3DToROS2(merged_cloud);

        cad_point_cloud_.header.frame_id = "camera_link";
        cad_point_cloud_.header.stamp = this->now();

        point_publisher_->publish(cad_point_cloud_);
        */

        /*
        int i_1 = 0;
        Eigen::Vector3d average_trans_1;
        Eigen::Vector3d average_deg_1;
        int i_2 = 0;
        Eigen::Vector3d average_trans_2;
        Eigen::Vector3d average_deg_2;
        int i_3 = 0;
        Eigen::Vector3d average_trans_3;
        Eigen::Vector3d average_deg_3;
        int i_4 = 0;
        Eigen::Vector3d average_trans_4;
        Eigen::Vector3d average_deg_4;
        int i_5 = 0;
        Eigen::Vector3d average_trans_5;
        Eigen::Vector3d average_deg_5;
        int i_6 = 0;
        Eigen::Vector3d average_trans_6;
        Eigen::Vector3d average_deg_6;

        if (!filtered_pose_matrix_1.isZero())
        {
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << 0.18, 0.45, 1.3;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 50, 0, 0;

            auto theory = Matrix_computation(parallel_vec, rotation_vec);
            Eigen::Matrix4d theory_matrix = theory.matrix().cast<double>();

            Eigen::Vector3d trans_error = calculate_translational_error_vector(theory_matrix, filtered_pose_matrix_1);
            Eigen::Vector3d rot_error_rad = calculate_rotational_error_vector(theory_matrix, filtered_pose_matrix_1);
            // ラジアンから度に変換
            Eigen::Vector3d rot_error_deg = rot_error_rad * (180.0 / M_PI);

            average_trans_1 = (trans_error.array() + average_trans_1.array() * i_1)/(i_1 + 1);
            average_deg_1 = (rot_error_deg.array() + average_deg_1.array() * i_1)/(i_1 + 1);
            i_1 += 1;
        }
        if (!filtered_pose_matrix_2.isZero())
        {
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << -0.5, 0.5, 2.55;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 90, 90, 30;

            auto theory = Matrix_computation(parallel_vec, rotation_vec);
            Eigen::Matrix4d theory_matrix = theory.matrix().cast<double>();

            Eigen::Vector3d trans_error = calculate_translational_error_vector(theory_matrix, filtered_pose_matrix_2);
            Eigen::Vector3d rot_error_rad = calculate_rotational_error_vector(theory_matrix, filtered_pose_matrix_2);
            // ラジアンから度に変換
            Eigen::Vector3d rot_error_deg = rot_error_rad * (180.0 / M_PI);

            average_trans_2 = (trans_error.array() + average_trans_2.array() * i_2)/(i_2 + 1);
            average_deg_2 = (rot_error_deg.array() + average_deg_2.array() * i_2)/(i_2 + 1);
            i_2 += 1;
        }
        if (!filtered_pose_matrix_3.isZero())
        {
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << 0.95, 0.4, 2.4;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 90, -88, -35;

            auto theory = Matrix_computation(parallel_vec, rotation_vec);
            Eigen::Matrix4d theory_matrix = theory.matrix().cast<double>();

            Eigen::Vector3d trans_error = calculate_translational_error_vector(theory_matrix, filtered_pose_matrix_3);
            Eigen::Vector3d rot_error_rad = calculate_rotational_error_vector(theory_matrix, filtered_pose_matrix_3);
            // ラジアンから度に変換
            Eigen::Vector3d rot_error_deg = rot_error_rad * (180.0 / M_PI);

            average_trans_3 = (trans_error.array() + average_trans_3.array() * i_3)/(i_3 + 1);
            average_deg_3 = (rot_error_deg.array() + average_deg_3.array() * i_3)/(i_3 + 1);
            i_3 += 1;
        }
        if (!filtered_pose_matrix_4.isZero())
        {
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << 0.18, 0.95, 1.35;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 95, 0, 0;

            auto theory = Matrix_computation(parallel_vec, rotation_vec);
            Eigen::Matrix4d theory_matrix = theory.matrix().cast<double>();

            Eigen::Vector3d trans_error = calculate_translational_error_vector(theory_matrix, filtered_pose_matrix_4);
            Eigen::Vector3d rot_error_rad = calculate_rotational_error_vector(theory_matrix, filtered_pose_matrix_4);
            // ラジアンから度に変換
            Eigen::Vector3d rot_error_deg = rot_error_rad * (180.0 / M_PI);

            average_trans_4 = (trans_error.array() + average_trans_2.array() * i_4)/(i_4 + 1);
            average_deg_4 = (rot_error_deg.array() + average_deg_4.array() * i_4)/(i_4 + 1);
            i_4 += 1;
        }
        if (!filtered_pose_matrix_5.isZero())
        {
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << -0.38, 0.95, 2.57;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 90, 90, -12;

            auto theory = Matrix_computation(parallel_vec, rotation_vec);
            Eigen::Matrix4d theory_matrix = theory.matrix().cast<double>();

            Eigen::Vector3d trans_error = calculate_translational_error_vector(theory_matrix, filtered_pose_matrix_5);
            Eigen::Vector3d rot_error_rad = calculate_rotational_error_vector(theory_matrix, filtered_pose_matrix_5);
            // ラジアンから度に変換
            Eigen::Vector3d rot_error_deg = rot_error_rad * (180.0 / M_PI);

            average_trans_5 = (trans_error.array() + average_trans_5.array() * i_5)/(i_5 + 1);
            average_deg_5 = (rot_error_deg.array() + average_deg_5.array() * i_5)/(i_5 + 1);
            i_5 += 1;
        }
        if (!filtered_pose_matrix_6.isZero())
        {
            Eigen::Matrix<float, 3, 1> parallel_vec;
            parallel_vec << 0.8, 0.8, 2.4;

            // int 回転変換
            Eigen::Matrix<int, 3, 1> rotation_vec;
            rotation_vec << 90, -88, 20;

            auto theory = Matrix_computation(parallel_vec, rotation_vec);
            Eigen::Matrix4d theory_matrix = theory.matrix().cast<double>();

            Eigen::Vector3d trans_error = calculate_translational_error_vector(theory_matrix, filtered_pose_matrix_6);
            Eigen::Vector3d rot_error_rad = calculate_rotational_error_vector(theory_matrix, filtered_pose_matrix_6);
            // ラジアンから度に変換
            Eigen::Vector3d rot_error_deg = rot_error_rad * (180.0 / M_PI);

            average_trans_6 = (trans_error.array() + average_trans_6.array() * i_6)/(i_6 + 1);
            average_deg_6 = (rot_error_deg.array() + average_deg_6.array() * i_6)/(i_6 + 1);
            i_6 += 1;
        }

        
        std::cout << "--- 3軸並進誤差 (x, y, z) 部品1 ---" << std::endl;
        std::cout << "err_x: " << average_trans_1.x() << " [m]" << std::endl;
        std::cout << "err_y: " << average_trans_1.y() << " [m]" << std::endl;
        std::cout << "err_z: " << average_trans_1.z() << " [m]" << std::endl;
        std::cout << "\n--- 3軸回転誤差 (Yaw, Pitch, Roll) 部品1 ---" << std::endl;
        std::cout << "err_yaw (Z): " << average_deg_1.x() << " [deg]" << std::endl;
        std::cout << "err_pitch (Y): " << average_deg_1.y() << " [deg]" << std::endl;
        std::cout << "err_roll (X): " << average_deg_1.z() << " [deg]" <<std::endl;

        std::cout << "\n--- 3軸並進誤差 (x, y, z) 部品2 ---" << std::endl;
        std::cout << "err_x: " << average_trans_2.x() << " [m]" << std::endl;
        std::cout << "err_y: " << average_trans_2.y() << " [m]" << std::endl;
        std::cout << "err_z: " << average_trans_2.z() << " [m]" << std::endl;
        std::cout << "\n--- 3軸回転誤差 (Yaw, Pitch, Roll) 部品2 ---" << std::endl;
        std::cout << "err_yaw (Z): " << average_deg_2.x() << " [deg]" << std::endl;
        std::cout << "err_pitch (Y): " << average_deg_2.y() << " [deg]" << std::endl;
        std::cout << "err_roll (X): " << average_deg_2.z() << " [deg]" <<std::endl;

        std::cout << "\n--- 3軸並進誤差 (x, y, z) 部品3 ---" << std::endl;
        std::cout << "err_x: " << average_trans_3.x() << " [m]" << std::endl;
        std::cout << "err_y: " << average_trans_3.y() << " [m]" << std::endl;
        std::cout << "err_z: " << average_trans_3.z() << " [m]" << std::endl;
        std::cout << "\n--- 3軸回転誤差 (Yaw, Pitch, Roll) 部品3 ---" << std::endl;
        std::cout << "err_yaw (Z): " << average_deg_3.x() << " [deg]" << std::endl;
        std::cout << "err_pitch (Y): " << average_deg_3.y() << " [deg]" << std::endl;
        std::cout << "err_roll (X): " << average_deg_3.z() << " [deg]" <<std::endl;

        std::cout << "\n--- 3軸並進誤差 (x, y, z) 部品4 ---" << std::endl;
        std::cout << "err_x: " << average_trans_4.x() << " [m]" << std::endl;
        std::cout << "err_y: " << average_trans_4.y() << " [m]" << std::endl;
        std::cout << "err_z: " << average_trans_4.z() << " [m]" << std::endl;
        std::cout << "\n--- 3軸回転誤差 (Yaw, Pitch, Roll) 部品4 ---" << std::endl;
        std::cout << "err_yaw (Z): " << average_deg_4.x() << " [deg]" << std::endl;
        std::cout << "err_pitch (Y): " << average_deg_4.y() << " [deg]" << std::endl;
        std::cout << "err_roll (X): " << average_deg_4.z() << " [deg]" <<std::endl;

        std::cout << "\n--- 3軸並進誤差 (x, y, z) 部品5 ---" << std::endl;
        std::cout << "err_x: " << average_trans_5.x() << " [m]" << std::endl;
        std::cout << "err_y: " << average_trans_5.y() << " [m]" << std::endl;
        std::cout << "err_z: " << average_trans_5.z() << " [m]" << std::endl;
        std::cout << "\n--- 3軸回転誤差 (Yaw, Pitch, Roll) 部品5 ---" << std::endl;
        std::cout << "err_yaw (Z): " << average_deg_5.x() << " [deg]" << std::endl;
        std::cout << "err_pitch (Y): " << average_deg_5.y() << " [deg]" << std::endl;
        std::cout << "err_roll (X): " << average_deg_5.z() << " [deg]" <<std::endl;

        std::cout << "\n--- 3軸並進誤差 (x, y, z) 部品6 ---" << std::endl;
        std::cout << "err_x: " << average_trans_6.x() << " [m]" << std::endl;
        std::cout << "err_y: " << average_trans_6.y() << " [m]" << std::endl;
        std::cout << "err_z: " << average_trans_6.z() << " [m]" << std::endl;
        std::cout << "\n--- 3軸回転誤差 (Yaw, Pitch, Roll) 部品6 ---" << std::endl;
        std::cout << "err_yaw (Z): " << average_deg_6.x() << " [deg]" << std::endl;
        std::cout << "err_pitch (Y): " << average_deg_6.y() << " [deg]" << std::endl;
        std::cout << "err_roll (X): " << average_deg_6.z() << " [deg]" <<std::endl;
        */

        std::cout << std::flush;
    }

    KalmanFilter7D kf_1_;
    KalmanFilter7D kf_2_;
    KalmanFilter7D kf_3_;
    KalmanFilter7D kf_4_;
    KalmanFilter7D kf_5_;
    KalmanFilter7D kf_6_;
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