#include <iostream>
#include <Eigen/Dense>
#include <cmath>

// M_PI (円周率) を使うため
#define _USE_MATH_DEFINES
#include <math.h>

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


// --- メイン関数 (テスト用) ---
/*
int main()
{
    // 真値: 単位行列 (原点)
    Eigen::Matrix4d T_gt = Eigen::Matrix4d::Identity();
    
    // 推定値: Xに0.1m, Yに-0.2m, Zに0.3m並進
    // かつ、Z軸周りに 10度(Yaw), Y軸周りに 20度(Pitch) 回転
    Eigen::Matrix4d T_est = Eigen::Matrix4d::Identity();
    
    // 並進
    T_est(0, 3) = 0.1;
    T_est(1, 3) = -0.2;
    T_est(2, 3) = 0.3;

    // 回転 (ZYX順)
    double yaw_deg = 10.0;
    double pitch_deg = 20.0;
    double roll_deg = 0.0;

    Eigen::AngleAxisd yawAngle(yaw_deg * M_PI / 180.0, Eigen::Vector3d::UnitZ());
    Eigen::AngleAxisd pitchAngle(pitch_deg * M_PI / 180.0, Eigen::Vector3d::UnitY());
    Eigen::AngleAxisd rollAngle(roll_deg * M_PI / 180.0, Eigen::Vector3d::UnitX());
    
    // 回転行列の合成順 (ZYX)
    T_est.block<3, 3>(0, 0) = yawAngle * pitchAngle * rollAngle;


    std::cout << "--- 3軸並進誤差 (x, y, z) ---" << std::endl;
    Eigen::Vector3d trans_error = calculate_translational_error_vector(T_gt, T_est);
    std::cout << "err_x: " << trans_error.x() << " [m]" << std::endl;
    std::cout << "err_y: " << trans_error.y() << " [m]" << std::endl;
    std::cout << "err_z: " << trans_error.z() << " [m]" << std::endl;

    // (参考) 前回答の「並進距離」誤差
    std::cout << "Total Distance Error: " << trans_error.norm() << " [m]" << std::endl;


    std::cout << "\n--- 3軸回転誤差 (Yaw, Pitch, Roll) ---" << std::endl;
    Eigen::Vector3d rot_error_rad = calculate_rotational_error_vector(T_gt, T_est);
    // ラジアンから度に変換
    Eigen::Vector3d rot_error_deg = rot_error_rad * (180.0 / M_PI);
    
    std::cout << "err_yaw (Z): " << rot_error_deg.x() << " [deg]" << std::endl;
    std::cout << "err_pitch (Y): " << rot_error_deg.y() << " [deg]" << std::endl;
    std::cout << "err_roll (X): " << rot_error_deg.z() << " [deg]" <<endl;

    return 0;
}
*/