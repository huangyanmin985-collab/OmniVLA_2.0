#include <unistd.h>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <ros/ros.h>
#include <sensor_msgs/Imu.h>

class canImuSubscriber
{
public:
  canImuSubscriber()
  : pnh_("~")
  {
    pnh_.param<std::string>("sub_topic", topic_, "/imu/canopen_msg");
    imu_sub_ = nh_.subscribe(topic_, 10, &canImuSubscriber::topic_callback, this);
    ROS_INFO("IMU Subscriber started on %s", topic_.c_str());
  }

private:
  void topic_callback(const sensor_msgs::Imu::ConstPtr &msg)
  {
    msg_count_++;
    if (msg_count_ % 100) {
      return;
    }

    std::ostringstream oss;

    oss << "\n========================================\n";
    oss << "Message Count: " << msg_count_;
    oss << "\n========================================\n";

    oss << "header: \n";
    oss << "\tstamp: \n";
    oss << "\t\tsecs: " << msg->header.stamp.sec << "\n";
    oss << "\t\tnanosecs: " << msg->header.stamp.nsec << "\n";
    oss << "\tframe_id: " << msg->header.frame_id << "\n";

    oss << "\nOrientation: \n";
    oss << "x: " << std::fixed << std::setprecision(18) << msg->orientation.x << "\n";
    oss << "y: " << std::fixed << std::setprecision(18) << msg->orientation.y << "\n";
    oss << "z: " << std::fixed << std::setprecision(18) << msg->orientation.z << "\n";
    oss << "w: " << std::fixed << std::setprecision(18) << msg->orientation.w << "\n";

    oss << "orientation_covariance: [";
    for (int i = 0; i < 9; i++) {
      oss << std::fixed << std::setprecision(1) << msg->orientation_covariance[i];
      if (i < 8) {
        oss << ", ";
      }
    }
    oss << "]\n";

    oss << "\nAngular_velocity:\n";
    oss << "\tx: " << std::fixed << std::setprecision(18) << msg->angular_velocity.x << "\n";
    oss << "\ty: " << std::fixed << std::setprecision(18) << msg->angular_velocity.y << "\n";
    oss << "\tz: " << std::fixed << std::setprecision(18) << msg->angular_velocity.z << "\n";

    oss << "angular_velocity_covariance: [";
    for (int i = 0; i < 9; i++) {
      oss << std::fixed << std::setprecision(1) << msg->angular_velocity_covariance[i];
      if (i < 8) {
        oss << ", ";
      }
    }
    oss << "]\n";

    oss << "\nLinear acceleration\n";
    oss << "\tx: " << std::fixed << std::setprecision(18) << msg->linear_acceleration.x << "\n";
    oss << "\ty: " << std::fixed << std::setprecision(18) << msg->linear_acceleration.y << "\n";
    oss << "\tz: " << std::fixed << std::setprecision(18) << msg->linear_acceleration.z << "\n";

    oss << "linear_acceleration_covariance: [";
    for (int i = 0; i < 9; i++) {
      oss << std::fixed << std::setprecision(1) << msg->linear_acceleration_covariance[i];
      if (i < 8) {
        oss << ", ";
      }
    }
    oss << "]\n";

    oss << "\n========================================\n";

    ROS_INFO("%s", oss.str().c_str());
  }

  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  ros::Subscriber imu_sub_;
  std::string topic_;
  uint64_t msg_count_{0};
};

int main(int argc, char **argv)
{
  ros::init(argc, argv, "can_imu_subscriber");
  canImuSubscriber node;
  ros::spin();
  return 0;
}
