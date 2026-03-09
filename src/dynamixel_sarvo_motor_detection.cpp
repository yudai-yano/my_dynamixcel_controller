#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "dynamixel_sdk/dynamixel_sdk.h"

// Dynamixel の設定
#define DEVICENAME              "/dev/ttyUSB0"
#define BAUDRATE                1000000
#define PROTOCOL_VERSION        2.0

// Dynamixel ID のリスト
std::vector<uint8_t> DXL_IDS = {1, 2, 3, 4}; // 使用するDynamixelのID

// 制御テーブルのアドレス (例: XM430の場合)
#define ADDR_PRO_TORQUE_ENABLE      64
#define ADDR_PRO_GOAL_POSITION      116
#define ADDR_PRO_PRESENT_POSITION   132

// その他の設定
#define TORQUE_ENABLE               1
#define TORQUE_DISABLE              0

class DynamixelController : public rclcpp::Node
{
public:
    DynamixelController() : Node("dynamixel_controller")
    {
        portHandler_ = dynamixel::PortHandler::getPortHandler(DEVICENAME);
        packetHandler_ = dynamixel::PacketHandler::getPacketHandler(PROTOCOL_VERSION);

        if (portHandler_->openPort()) 
        {
            RCLCPP_INFO(this->get_logger(), "Succeeded to open the port!");
        } 
        else 
        {
            RCLCPP_ERROR(this->get_logger(), "Failed to open the port!");
            rclcpp::shutdown();
            return;
        }

        if (portHandler_->setBaudRate(BAUDRATE)) 
        {
            RCLCPP_INFO(this->get_logger(), "Succeeded to set the baudrate!");
        } 
        else 
        {
            RCLCPP_ERROR(this->get_logger(), "Failed to set the baudrate!");
            rclcpp::shutdown();
            return;
        }

        // Dynamixel のトルクON (各Dynamixelに対して)
        for (uint8_t id : DXL_IDS) 
        {
            dxl_comm_result_ = packetHandler_->write1ByteTxRx(portHandler_, id, ADDR_PRO_TORQUE_ENABLE, TORQUE_ENABLE, &dxl_error_);
            if (dxl_comm_result_ != COMM_SUCCESS) 
            {
                // 修正1: packetHandler_->getTxRxResult() を正しく呼び出す
                RCLCPP_ERROR(this->get_logger(), "Failed to enable torque for ID %d: %s", id, packetHandler_->getTxRxResult(dxl_comm_result_));
            } 
            else if (dxl_error_ != 0) 
            {
                RCLCPP_ERROR(this->get_logger(), "Dynamixel error for ID %d: %s", id, packetHandler_->getRxPacketError(dxl_error_));
            } 
            else 
            {
                RCLCPP_INFO(this->get_logger(), "Dynamixel ID %d has been successfully connected and torque enabled.", id);
            }
        }

        // 複数台の現在位置を読み取るためのSyncRead
        groupSyncRead_ = new dynamixel::GroupSyncRead(portHandler_, packetHandler_, ADDR_PRO_PRESENT_POSITION, 4); // 4バイト読み取り

        for (uint8_t id : DXL_IDS) 
        {
            groupSyncRead_->addParam(id);
        }

        joint_state_publisher_ = this->create_publisher<sensor_msgs::msg::JointState>("joint_states", 10);
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100), std::bind(&DynamixelController::read_and_publish_joint_states, this));
    }

    ~DynamixelController()
    {
        // Dynamixel のトルクOFF (各Dynamixelに対して)
        for (uint8_t id : DXL_IDS) 
        {
            packetHandler_->write1ByteTxRx(portHandler_, id, ADDR_PRO_TORQUE_ENABLE, TORQUE_DISABLE, &dxl_error_);
        }
        // ここで PortHandler を閉じるのは、デストラクタの最後に行うのが安全
        portHandler_->closePort();
        delete groupSyncRead_; // new で確保したメモリを解放
    }

private:
    void read_and_publish_joint_states()
    {
        dxl_comm_result_ = groupSyncRead_->txRxPacket();
        if (dxl_comm_result_ != COMM_SUCCESS) 
        {
            RCLCPP_ERROR(this->get_logger(), "SyncRead failed: %s", packetHandler_->getTxRxResult(dxl_comm_result_));
            // エラーの場合はここでreturnして、不正なデータでパブリッシュしない
            return;
        }

        auto joint_state_msg = sensor_msgs::msg::JointState();
        joint_state_msg.header.stamp = this->get_clock()->now();
        joint_state_msg.name.resize(DXL_IDS.size());
        joint_state_msg.position.resize(DXL_IDS.size());

        for (size_t i = 0; i < DXL_IDS.size(); ++i) 
        {
            uint8_t id = DXL_IDS[i];
            // 修正2: groupSyncRead_->is_available() を正しく呼び出す
            if (groupSyncRead_->isAvailable(id, ADDR_PRO_PRESENT_POSITION, 4)) 
            {
                uint32_t present_position = groupSyncRead_->getData(id, ADDR_PRO_PRESENT_POSITION, 4);
                joint_state_msg.name[i] = "dynamixel_" + std::to_string(id) + "_joint"; // 例: dynamixel_1_joint
                // RAW値をラジアンに変換 (XL430の場合: 4096ステップで360度)
                // 360.0 / 4096.0 は度、それをラジアンに変換するために M_PI / 180.0 をかける
                joint_state_msg.position[i] = (double)present_position * (360.0 / 4096.0) * (M_PI / 180.0);
            } 
            else 
            {
                RCLCPP_WARN(this->get_logger(), "Failed to get data for Dynamixel ID %d. Data not available from SyncRead.", id);
                // データが取得できなかった場合は、そのジョイントの値をNaNなどに設定することも検討
                joint_state_msg.name[i] = "dynamixel_" + std::to_string(id) + "_joint";
                joint_state_msg.position[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
        joint_state_publisher_->publish(joint_state_msg);
    }

    dynamixel::PortHandler *portHandler_;
    dynamixel::PacketHandler *packetHandler_;
    dynamixel::GroupSyncRead *groupSyncRead_;
    int dxl_comm_result_ = COMM_TX_FAIL;
    uint8_t dxl_error_ = 0;

    rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_state_publisher_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DynamixelController>());
    rclcpp::shutdown();
    return 0;
}