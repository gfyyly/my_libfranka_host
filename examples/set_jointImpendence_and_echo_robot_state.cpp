// Copyright (c) 2023 Franka Robotics GmbH
// Use of this source code is governed by the Apache-2.0 license, see LICENSE
#include <iostream>

#include <franka/exception.h>
#include <franka/robot.h>


#include <sstream>
#include <iomanip>
#include <array>
#include <string>
#include <iomanip>

// 通用的 array 转字符串函数
template <size_t N>
std::string arrayToString(const std::array<double, N>& arr, 
                          int precision = 4,          // 小数位数
                          const std::string& separator = ", ") {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision);
    oss << "[";
    for (size_t i = 0; i < N; ++i) {
        oss << arr[i];
        if (i < N - 1) oss << separator;
    }
    oss << "]";
    return oss.str();
}

/**
 * @example echo_robot_state.cpp
 * An example showing how to continuously read the robot state.
 */

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <robot-hostname>" << std::endl;
    return -1;
  }

  try {
    franka::Robot robot(argv[1]);

    size_t count = 0;
    robot.read([&count](const franka::RobotState& robot_state) {
      // Printing to std::cout adds a delay. This is acceptable for a read loop such as this, but
      // should not be done in a control loop.
      // std::cout << robot_state << std::endl;
      std::cout << "q: " << arrayToString(robot_state.q) << std::endl;
      std::cout << "O_T_EE: " << arrayToString(robot_state.O_T_EE) << std::endl;
      std::cout << "F_T_EE: " << arrayToString(robot_state.F_T_EE) << std::endl;

      return count++ < 0;
    });
    //  robot.setJointImpedance({{300, 300, 300, 300, 300, 300, 300}});
    
    std::cout << "Done." << std::endl;
  } catch (franka::Exception const& e) {
    std::cout << e.what() << std::endl;
    return -1;
  }

  return 0;
}