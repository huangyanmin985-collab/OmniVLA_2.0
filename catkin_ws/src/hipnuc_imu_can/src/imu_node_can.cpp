#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/MagneticField.h>
#include <geometry_msgs/Vector3Stamped.h>

#include <atomic>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

#ifdef __cplusplus
extern "C" {
#endif

#include <errno.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <net/if.h>
#include <linux/can.h>
#include <linux/can/raw.h>

#include "hipnuc_dec.h"
#include "canopen_parser.h"
#include "hipnuc_can_common.h"
#include "hipnuc_j1939_parser.h"

#ifdef __cplusplus
}
#endif

#define GRA_ACC     (9.8)
#define DEG_TO_RAD  (0.01745329)

#define TPDO1_BASE  0x180
#define TPDO2_BASE  0x280
#define TPDO3_BASE  0x380
#define TPDO4_BASE  0x480
#define TPDO6_BASE  0x680
#define TPDO7_BASE  0x780

#define J1939_PGN_TIME       0xFF2F
#define J1939_PGN_ACCEL      0xFF34
#define J1939_PGN_GYRO       0xFF37
#define J1939_PGN_MAG        0xFF3A
#define J1939_PGN_PITCH_ROLL 0xFF3D
#define J1939_PGN_YAW        0xFF41
#define J1939_PGN_QUAT       0xFF46
#define J1939_PGN_INCLINE    0xFF4A

namespace hipnuc_driver {
class CanImuPublisher
{
public:
  CanImuPublisher()
  : pnh_("~")
  {
    pnh_.param<std::string>("can_port", can_port, "can0");
    pnh_.param<int>("baud_rate", baudrate, 500000);
    pnh_.param<int>("node_id", node_id, 8);
    pnh_.param<std::string>("frame_id", frame_id, "imu_link");
    pnh_.param<std::string>("imu_topic_canopen", imu_topic_canopen, "/imu/canopen_msg");
    pnh_.param<std::string>("euler_topic_canopen", euler_topic_canopen, "/euler/canopen_msg");
    pnh_.param<std::string>("imu_topic_j1939", imu_topic_j1939, "/imu/j1939_msg");
    pnh_.param<std::string>("mag_topic_j1939", mag_topic_j1939, "/mag/j1939_msg");
    pnh_.param<std::string>("euler_topic_j1939", euler_topic_j1939, "/euler/j1939_msg");
    pnh_.param<std::string>("inclination_topic_canopen", inclination_topic_canopen, "/inclination/canopen_msg");
    pnh_.param<std::string>("inclination_topic_j1939", inclination_topic_j1939, "/inclination/j1939_msg");
    pnh_.param<bool>("imu_switch", imu_switch, false);
    pnh_.param<bool>("euler_switch", euler_switch, false);
    pnh_.param<bool>("mag_switch", mag_switch, false);
    pnh_.param<bool>("inclination_switch", inclination_switch, true);

    ROS_INFO("can_port: %s", can_port.c_str());
    ROS_INFO("baud_rate: %d", baudrate);
    ROS_INFO("node_id : %d", node_id);
    ROS_INFO("frame_id: %s", frame_id.c_str());
    ROS_INFO("imu_topic_canopen: %s", imu_topic_canopen.c_str());
    ROS_INFO("euler_topic_canopen: %s", euler_topic_canopen.c_str());
    ROS_INFO("imu_topic_j1939: %s", imu_topic_j1939.c_str());
    ROS_INFO("mag_topic_j1939: %s", mag_topic_j1939.c_str());
    ROS_INFO("euler_topic_j1939: %s", euler_topic_j1939.c_str());
    ROS_INFO("inclination_topic_canopen: %s", inclination_topic_canopen.c_str());
    ROS_INFO("inclination_topic_j1939: %s", inclination_topic_j1939.c_str());
    ROS_INFO("imu_switch: %d", imu_switch);
    ROS_INFO("euler_switch: %d", euler_switch);
    ROS_INFO("mag_switch: %d", mag_switch);
    ROS_INFO("inclination_switch: %d", inclination_switch);

    imu_canopen_pub = nh_.advertise<sensor_msgs::Imu>(imu_topic_canopen, 10);
    euler_canopen_pub = nh_.advertise<geometry_msgs::Vector3Stamped>(euler_topic_canopen, 10);
    imu_j1939_pub = nh_.advertise<sensor_msgs::Imu>(imu_topic_j1939, 10);
    mag_j1939_pub = nh_.advertise<sensor_msgs::MagneticField>(mag_topic_j1939, 10);
    euler_j1939_pub = nh_.advertise<geometry_msgs::Vector3Stamped>(euler_topic_j1939, 10);
    inclination_canopen_pub = nh_.advertise<geometry_msgs::Vector3Stamped>(inclination_topic_canopen, 10);
    inclination_j1939_pub = nh_.advertise<geometry_msgs::Vector3Stamped>(inclination_topic_j1939, 10);

    open_can_socket();
    reader_thread = std::thread([this]() { read_loop(); });

    ROS_INFO("Reading SocketCAN from %s, publishing imu data", can_port.c_str());
  }

  ~CanImuPublisher()
  {
    stop = true;
    if (can_fd >= 0) {
      ::shutdown(can_fd, SHUT_RDWR);
    }

    if (reader_thread.joinable()) {
      reader_thread.join();
    }

    if (can_fd >= 0) {
      ::close(can_fd);
    }
  }

private:
  void open_can_socket()
  {
    can_fd = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (can_fd < 0) {
      throw std::runtime_error(std::string("socket(PF_CAN) failed: ") + strerror(errno));
    }

    struct ifreq ifr;
    memset(&ifr, 0, sizeof(ifr));
    strncpy(ifr.ifr_name, can_port.c_str(), IFNAMSIZ - 1);

    if (::ioctl(can_fd, SIOCGIFINDEX, &ifr) < 0) {
      throw std::runtime_error(std::string("ioctl(SIOCGIFINDEX) failed: ") + strerror(errno));
    }

    sockaddr_can addr;
    memset(&addr, 0, sizeof(addr));
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;

    if (::bind(can_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
      throw std::runtime_error(std::string("bind(AF_CAN) failed: ") + strerror(errno));
    }
  }

  void handle_j1939_frame(const can_frame &frame)
  {
    imu_frame.can_id = frame.can_id;
    imu_frame.can_dlc = frame.can_dlc;
    memcpy(imu_frame.data, frame.data, sizeof(imu_frame.data));
    hipnuc_j1939_parse_frame(&imu_frame, &imu_j1939_data);

    if (frame.can_dlc < 6) {
      return;
    }

    switch ((frame.can_id & 0xffff00) >> 8) {
      case J1939_PGN_TIME:
        j1939_data_flag |= 1 << 0;
        break;
      case J1939_PGN_ACCEL:
        j1939_data_flag |= 1 << 1;
        break;
      case J1939_PGN_GYRO:
        j1939_data_flag |= 1 << 2;
        break;
      case J1939_PGN_MAG:
        j1939_data_flag |= 1 << 3;
        break;
      case J1939_PGN_PITCH_ROLL:
        j1939_data_flag |= 1 << 4;
        break;
      case J1939_PGN_YAW:
        j1939_data_flag |= 1 << 5;
        break;
      case J1939_PGN_QUAT:
        j1939_data_flag |= 1 << 6;
        break;
      case J1939_PGN_INCLINE:
        j1939_data_flag |= 1 << 7;
        break;
      default:
        break;
    }

    if (inclination_switch && (j1939_data_flag & (1 << 7)) == (1 << 7)) {
      j1939_data_flag &= ~(1 << 7);

      inclination_j1939_msg.header.stamp = ros::Time::now();
      inclination_j1939_msg.header.frame_id = frame_id;
      inclination_j1939_msg.vector.x = imu_j1939_data.incli_x;
      inclination_j1939_msg.vector.y = imu_j1939_data.incli_y;
      inclination_j1939_msg.vector.z = 0.0;

      inclination_j1939_pub.publish(inclination_j1939_msg);
    }

    if (imu_switch && (j1939_data_flag & ((1 << 6) | (1 << 2) | (1 << 1))) == ((1 << 6) | (1 << 2) | (1 << 1))) {
      j1939_data_flag &= ~((1 << 6) | (1 << 2) | (1 << 1));
      imu_j1939_msg.header.stamp = ros::Time::now();
      imu_j1939_msg.header.frame_id = frame_id;

      imu_j1939_msg.linear_acceleration.x = imu_j1939_data.acc_x * GRA_ACC;
      imu_j1939_msg.linear_acceleration.y = imu_j1939_data.acc_y * GRA_ACC;
      imu_j1939_msg.linear_acceleration.z = imu_j1939_data.acc_z * GRA_ACC;

      imu_j1939_msg.angular_velocity.x = imu_j1939_data.gyr_x * DEG_TO_RAD;
      imu_j1939_msg.angular_velocity.y = imu_j1939_data.gyr_y * DEG_TO_RAD;
      imu_j1939_msg.angular_velocity.z = imu_j1939_data.gyr_z * DEG_TO_RAD;

      imu_j1939_msg.orientation.w = imu_j1939_data.quat_w;
      imu_j1939_msg.orientation.x = imu_j1939_data.quat_x;
      imu_j1939_msg.orientation.y = imu_j1939_data.quat_y;
      imu_j1939_msg.orientation.z = imu_j1939_data.quat_z;

      imu_j1939_pub.publish(imu_j1939_msg);
    }

    if (euler_switch && (j1939_data_flag & ((1 << 4) | (1 << 5))) == ((1 << 4) | (1 << 5))) {
      j1939_data_flag &= ~((1 << 4) | (1 << 5));

      euler_j1939_msg.header.stamp = ros::Time::now();
      euler_j1939_msg.header.frame_id = frame_id;

      euler_j1939_msg.vector.x = imu_j1939_data.roll * DEG_TO_RAD;
      euler_j1939_msg.vector.y = imu_j1939_data.pitch * DEG_TO_RAD;
      euler_j1939_msg.vector.z = imu_j1939_data.imu_yaw * DEG_TO_RAD;

      euler_j1939_pub.publish(euler_j1939_msg);
    }

    if (mag_switch && (j1939_data_flag & (1 << 3)) == (1 << 3)) {
      j1939_data_flag &= ~(1 << 3);

      mag_j1939_msg.header.stamp = ros::Time::now();
      mag_j1939_msg.header.frame_id = frame_id;

      mag_j1939_msg.magnetic_field.x = imu_j1939_data.mag_x * 1e-6;
      mag_j1939_msg.magnetic_field.y = imu_j1939_data.mag_y * 1e-6;
      mag_j1939_msg.magnetic_field.z = imu_j1939_data.mag_z * 1e-6;

      mag_j1939_pub.publish(mag_j1939_msg);
    }
  }

  void handle_canopen_frame(const can_frame &frame)
  {
    imu_frame.can_id = frame.can_id & CAN_SFF_MASK;
    imu_frame.can_dlc = frame.can_dlc;
    memcpy(imu_frame.data, frame.data, sizeof(imu_frame.data));
    canopen_parse_frame(&imu_frame, &imu_canopen_data);

    if (frame.can_dlc < 6) {
      return;
    }

    std::ostringstream oss;
    oss << can_port << " " << std::hex << std::uppercase << std::setfill('0') << std::setw(3)
        << frame.can_id << " [" << std::dec << static_cast<int>(frame.can_dlc) << "] ";

    for (int i = 0; i < frame.can_dlc; i++) {
      oss << std::hex << std::uppercase << std::setfill('0') << std::setw(2)
          << static_cast<int>(frame.data[i]) << " ";
    }

    switch (frame.can_id & 0x780) {
      case TPDO1_BASE:
        canopen_data_flag |= 1 << 0;
        oss << "  " << std::setw(3) << static_cast<float>(imu_canopen_data.acc_x) << " " << static_cast<float>(imu_canopen_data.acc_y) << " " << static_cast<float>(imu_canopen_data.acc_z) << " ";
        break;
      case TPDO2_BASE:
        canopen_data_flag |= 1 << 1;
        oss << "  " << std::setw(3) << static_cast<float>(imu_canopen_data.gyr_x) << " " << static_cast<float>(imu_canopen_data.gyr_y) << " " << static_cast<float>(imu_canopen_data.gyr_z) << " ";
        break;
      case TPDO3_BASE:
        canopen_data_flag |= 1 << 2;
        oss << "  " << std::setw(3) << static_cast<float>(imu_canopen_data.roll * 180 / 3.1415926) << " " << static_cast<float>(imu_canopen_data.pitch * 180 / 3.1415926) << " " << static_cast<float>(imu_canopen_data.imu_yaw * 180 / 3.1415926) << " ";
        break;
      case TPDO4_BASE:
        canopen_data_flag |= 1 << 3;
        oss << "  " << std::setw(3) << static_cast<float>(imu_canopen_data.quat_w) << " " << static_cast<float>(imu_canopen_data.quat_x) << " " << static_cast<float>(imu_canopen_data.quat_y) << " " << static_cast<float>(imu_canopen_data.quat_z) << " ";
        break;
      case TPDO6_BASE:
        canopen_data_flag |= 1 << 4;
        break;
      case TPDO7_BASE:
        canopen_data_flag |= 1 << 5;
        oss << "  " << std::setw(3) << static_cast<float>(imu_canopen_data.incli_x) << " " << static_cast<float>(imu_canopen_data.incli_y) << " ";
        break;
      default:
        oss << "  unknow can id: " << static_cast<int>(frame.can_id);
        break;
    }

    if (imu_switch && (canopen_data_flag & (1 | (1 << 1) | (1 << 3))) == (1 | (1 << 1) | (1 << 3))) {
      canopen_data_flag &= ~(1 | (1 << 1) | (1 << 3));

      imu_canopen_msg.header.stamp = ros::Time::now();
      imu_canopen_msg.header.frame_id = frame_id;

      imu_canopen_msg.linear_acceleration.x = imu_canopen_data.acc_x;
      imu_canopen_msg.linear_acceleration.y = imu_canopen_data.acc_y;
      imu_canopen_msg.linear_acceleration.z = imu_canopen_data.acc_z;

      imu_canopen_msg.angular_velocity.x = imu_canopen_data.gyr_x;
      imu_canopen_msg.angular_velocity.y = imu_canopen_data.gyr_y;
      imu_canopen_msg.angular_velocity.z = imu_canopen_data.gyr_z;

      imu_canopen_msg.orientation.w = imu_canopen_data.quat_w;
      imu_canopen_msg.orientation.x = imu_canopen_data.quat_x;
      imu_canopen_msg.orientation.y = imu_canopen_data.quat_y;
      imu_canopen_msg.orientation.z = imu_canopen_data.quat_z;

      imu_canopen_pub.publish(imu_canopen_msg);
    }

    if (euler_switch && (canopen_data_flag & (1 << 2)) == (1 << 2)) {
      canopen_data_flag &= ~(1 << 2);

      euler_canopen_msg.header.stamp = ros::Time::now();
      euler_canopen_msg.header.frame_id = frame_id;

      euler_canopen_msg.vector.x = imu_canopen_data.roll;
      euler_canopen_msg.vector.y = imu_canopen_data.pitch;
      euler_canopen_msg.vector.z = imu_canopen_data.imu_yaw;

      euler_canopen_pub.publish(euler_canopen_msg);
    }

    if (inclination_switch && (canopen_data_flag & (1 << 5)) == (1 << 5)) {
      canopen_data_flag &= ~(1 << 5);

      inclination_canopen_msg.header.stamp = ros::Time::now();
      inclination_canopen_msg.header.frame_id = frame_id;

      inclination_canopen_msg.vector.x = imu_canopen_data.incli_x;
      inclination_canopen_msg.vector.y = imu_canopen_data.incli_y;
      inclination_canopen_msg.vector.z = 0.0;

      inclination_canopen_pub.publish(inclination_canopen_msg);
    }
  }

  void read_loop()
  {
    while (ros::ok() && !stop) {
      struct can_frame frame;
      const int nbytes = ::read(can_fd, &frame, sizeof(frame));
      if (nbytes < 0) {
        if (!stop) {
          ROS_ERROR_THROTTLE(2.0, "CAN read error: %s", strerror(errno));
          continue;
        }
      }

      if (static_cast<size_t>(nbytes) < sizeof(struct can_frame)) {
        continue;
      }

      if ((frame.can_id & 0x7f) != static_cast<unsigned int>(node_id)) {
        continue;
      }

      if (frame.can_id & CAN_EFF_FLAG) {
        handle_j1939_frame(frame);
      } else {
        handle_canopen_frame(frame);
      }
    }
  }

  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  uint16_t canopen_data_flag = 0;
  uint16_t j1939_data_flag = 0;
  std::string can_port;
  std::string frame_id;
  std::string imu_topic_canopen;
  std::string imu_topic_j1939;
  std::string euler_topic_canopen;
  std::string euler_topic_j1939;
  std::string mag_topic_j1939;
  std::string inclination_topic_canopen;
  std::string inclination_topic_j1939;
  bool imu_switch;
  bool euler_switch;
  bool mag_switch;
  bool inclination_switch;
  int can_fd{-1};
  int baudrate;
  int node_id{-1};

  hipnuc_can_frame_t imu_frame;
  can_sensor_data_t imu_canopen_data, imu_j1939_data;

  ros::Publisher imu_canopen_pub, imu_j1939_pub;
  ros::Publisher mag_j1939_pub;
  ros::Publisher euler_canopen_pub, euler_j1939_pub;
  ros::Publisher inclination_canopen_pub, inclination_j1939_pub;

  std::thread reader_thread;
  std::atomic<bool> stop{false};

  sensor_msgs::Imu imu_canopen_msg, imu_j1939_msg;
  sensor_msgs::MagneticField mag_j1939_msg;
  geometry_msgs::Vector3Stamped euler_canopen_msg, euler_j1939_msg;
  geometry_msgs::Vector3Stamped inclination_canopen_msg, inclination_j1939_msg;
};
}

int main(int argc, char **argv)
{
  ros::init(argc, argv, "canImuPublisher");

  try {
    hipnuc_driver::CanImuPublisher node;
    ros::spin();
  } catch (const std::exception &e) {
    fprintf(stderr, "Fatal: %s\n", e.what());
    return 1;
  }

  return 0;
}
