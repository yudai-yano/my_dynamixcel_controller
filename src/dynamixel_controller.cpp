#include "rclcpp/rclcpp.hpp"
#include "dynamixel_sdk/dynamixel_sdk.h"
#include <chrono>
#include <vector>
#include <limits>

using namespace std::chrono_literals;

// 通信設定
#define DEVICENAME              "/dev/ttyUSB0"
#define BAUDRATE                1000000
#define PROTOCOL_VERSION        2.0

// 制御テーブル（例: XM430-W210）
#define ADDR_TORQUE_ENABLE       64
#define ADDR_LED                 65
#define ADDR_OPERATING_MODE      11
#define ADDR_GOAL_VELOCITY       104

#define LEN_GOAL_VELOCITY        4

#define TORQUE_ENABLE            1
#define TORQUE_DISABLE           0
#define VELOCITY_MODE            1

class DynamixelController : public rclcpp::Node
{
    public:
        DynamixelController()
        : Node("dynamixel_sdk_velocity_node"), step_(0)
        {
            // ポートとパケットハンドラ
            portHandler_ = dynamixel::PortHandler::getPortHandler(DEVICENAME);
            packetHandler_ = dynamixel::PacketHandler::getPacketHandler(PROTOCOL_VERSION);

            if (!portHandler_->openPort()) 
            {
                RCLCPP_ERROR(this->get_logger(), "Failed to open port");
                rclcpp::shutdown();
                return;
            }

            if (!portHandler_->setBaudRate(BAUDRATE)) 
            {
                RCLCPP_ERROR(this->get_logger(), "Failed to set baudrate");
                rclcpp::shutdown();
                return;
            }

            // 使用するID（ハードコード or スキャン）
            dxl_ids_ = {1, 2, 3, 4};  // 手動設定。必要に応じてスキャンも可。

            // モード・トルクON・LED ON 設定
            for (auto id : dxl_ids_) 
            {
                writeByte(id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE); // 必須: モード変更前にトルクOFF
                writeByte(id, ADDR_OPERATING_MODE, VELOCITY_MODE);
                writeByte(id, ADDR_TORQUE_ENABLE, TORQUE_ENABLE);
                writeByte(id, ADDR_LED, 1);
            }

            // タイマー起動
            timer_ = this->create_wall_timer(5s, std::bind(&DynamixelController::controlLoop, this));
        }

        ~DynamixelController()
        {
            for (auto id : dxl_ids_) 
            {
                write4Byte(id, ADDR_GOAL_VELOCITY, 0);
                writeByte(id, ADDR_LED, 0);
                writeByte(id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE);
            }
            portHandler_->closePort();
        }

    private:
        void controlLoop()
        {
            const int32_t Vel = 10;          // 単位: [0.229rpm/LSB] (XM430)
            const int32_t reverse_Vel = -10;

            if (step_ >= dxl_ids_.size() * 3) 
            {
                RCLCPP_INFO(this->get_logger(), "Motion complete. Stopping timer.");
                timer_->cancel();
                return;
            }

            int idx = step_ / 3;
            int phase = step_ % 3;
            uint8_t id = dxl_ids_[idx];

            switch (phase) 
            {
                case 0:
                    RCLCPP_INFO(this->get_logger(), "Moving servo %d forward", id);
                    write4Byte(id, ADDR_GOAL_VELOCITY, Vel);
                    break;
                case 1:
                    RCLCPP_INFO(this->get_logger(), "Moving servo %d reverse", id);
                    write4Byte(id, ADDR_GOAL_VELOCITY, reverse_Vel);
                    break;
                case 2:
                    RCLCPP_INFO(this->get_logger(), "Stopping servo %d", id);
                    write4Byte(id, ADDR_GOAL_VELOCITY, 0);
                    break;
            }

            step_++;
        }

        void writeByte(uint8_t id, uint16_t addr, uint8_t value)
        {
            uint8_t dxl_error = 0;
            int dxl_comm_result = packetHandler_->write1ByteTxRx(portHandler_, id, addr, value, &dxl_error);
            if (dxl_comm_result != COMM_SUCCESS) 
            {
                RCLCPP_ERROR(this->get_logger(), "Comm Error [ID:%d]: %s", id, packetHandler_->getTxRxResult(dxl_comm_result));
            } 
            else if (dxl_error != 0) 
            {
                RCLCPP_ERROR(this->get_logger(), "Packet Error [ID:%d]: %s", id, packetHandler_->getRxPacketError(dxl_error));
            }
        }

        void write4Byte(uint8_t id, uint16_t addr, int32_t value)
        {
            uint8_t dxl_error = 0;
            int dxl_comm_result = packetHandler_->write4ByteTxRx(portHandler_, id, addr, static_cast<uint32_t>(value), &dxl_error);
            if (dxl_comm_result != COMM_SUCCESS) 
            {
                RCLCPP_ERROR(this->get_logger(), "Comm Error [ID:%d]: %s", id, packetHandler_->getTxRxResult(dxl_comm_result));
            } 
            else if (dxl_error != 0) 
            {
                RCLCPP_ERROR(this->get_logger(), "Packet Error [ID:%d]: %s", id, packetHandler_->getRxPacketError(dxl_error));
            }
        }

        // メンバ変数
        dynamixel::PortHandler *portHandler_;
        dynamixel::PacketHandler *packetHandler_;
        rclcpp::TimerBase::SharedPtr timer_;
        std::vector<uint8_t> dxl_ids_;
        int step_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<DynamixelController>());
    rclcpp::shutdown();
    return 0;
}
