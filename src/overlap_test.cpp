#include <memory>
#include <vector>
#include <string>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <rclcpp/rclcpp.hpp>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>

using PointT = pcl::PointXYZ;
using namespace std::chrono_literals;

//---------------------------------------------------
// 重なりを削除し、削除数と割合も計算する関数
//---------------------------------------------------
pcl::PointCloud<PointT>::Ptr subtractOverlapWithStats(
    const pcl::PointCloud<PointT>::Ptr& cloudA,
    const pcl::PointCloud<PointT>::Ptr& cloudB,
    float radius,
    float& removed_ratio,   // 出力: 削除割合
    size_t& removed_count   // 出力: 削除数
)
{
    pcl::KdTreeFLANN<PointT> kdtree;
    kdtree.setInputCloud(cloudB);

    pcl::PointCloud<PointT>::Ptr result(new pcl::PointCloud<PointT>);
    removed_count = 0;

    for (const auto& point : cloudA->points) {
        std::vector<int> indices;
        std::vector<float> sqr_dists;
        if (kdtree.radiusSearch(point, radius, indices, sqr_dists) == 0) {
            result->points.push_back(point);
        } else {
            removed_count++;
        }
    }

    result->width  = result->points.size();
    result->height = 1;
    result->is_dense = true;

    removed_ratio = static_cast<float>(removed_count) / cloudA->points.size();
    return result;
}

//---------------------------------------------------
// ROS2ノードクラス
//---------------------------------------------------
class PointCloudOverlapFilterNode : public rclcpp::Node
{
public:
    pcl::PointCloud<PointT>::Ptr cloud_a_;
    pcl::PointCloud<PointT>::Ptr cloud_b_;
    PointCloudOverlapFilterNode() : Node("pointcloud_overlap_filter_node")
    {
        // サブスクライバ
        sub_cloud_a_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/test/CAD_confimation", 10,
            std::bind(&PointCloudOverlapFilterNode::callbackCloudA, this, std::placeholders::_1)
        );
        sub_cloud_b_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/test/hand_position", 10,
            std::bind(&PointCloudOverlapFilterNode::callbackCloudB, this, std::placeholders::_1)
        );

        // パブリッシャ
        pub_filtered_cloud_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/cloud_a_filtered", 10);
        timer_ = this->create_wall_timer(
            500ms, std::bind(&PointCloudOverlapFilterNode::timer_callback, this));
    }

private:

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_a_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_cloud_b_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_filtered_cloud_;
    rclcpp::TimerBase::SharedPtr timer_;

    void callbackCloudA(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        cloud_a_.reset(new pcl::PointCloud<PointT>);
        pcl::fromROSMsg(*msg, *cloud_a_);
        // processIfReady();
    }

    void callbackCloudB(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        cloud_b_.reset(new pcl::PointCloud<PointT>);
        pcl::fromROSMsg(*msg, *cloud_b_);
        // processIfReady();
    }

    void timer_callback()
    {
        if (!cloud_a_ || !cloud_b_) 
        {
            RCLCPP_INFO(this->get_logger(), "どっちかが見つかりません");
            return;
        }
        float removed_ratio;
        size_t removed_count;

        auto filtered_cloud = subtractOverlapWithStats(
            cloud_a_, cloud_b_, 0.05f, // 半径5mm
            removed_ratio, removed_count
        );

        // ROS2ログ出力
        RCLCPP_INFO(this->get_logger(),
                    "削除数: %zu, 削除割合: %.2f%%",
                    removed_count, removed_ratio * 100.0f);

        // Publish
        sensor_msgs::msg::PointCloud2 output_msg;
        pcl::toROSMsg(*filtered_cloud, output_msg);
        output_msg.header.frame_id = "camera_link";
        output_msg.header.stamp = this->now();
        pub_filtered_cloud_->publish(output_msg);
    }
};

//---------------------------------------------------
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<PointCloudOverlapFilterNode>());
    rclcpp::shutdown();
    return 0;
}
