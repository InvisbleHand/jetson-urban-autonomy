#!/usr/bin/env python3

import rospy
import struct
import os
from geometry_msgs.msg import Twist

# 定义摇杆事件常量
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80

# 摇杆模式定义
JS_MODE_1 = 1
JS_MODE_2 = 2

class EprobotJoy:
    """
    摇杆控制机器人移动的类
    pt20260116
    该类负责读取摇杆设备输入，解析摇杆事件，并根据摇杆状态发布速度控制命令
    支持两种摇杆模式，可通过按钮调节最大线速度和角速度
    """
    def __init__(self):
        """
        初始化EprobotJoy对象
        
        初始化摇杆设备文件描述符和各轴初始值，获取ROS参数配置，
        创建速度命令发布者并打开摇杆设备
        """
        self.joystick_fd = -1
        self.leftVertical = 0
        self.rightVertical = 0
        self.rightHorizontal = 0
        self.leftHorizontal = 0
        
        # 获取参数
        self.joystick_device = rospy.get_param('~joystick_device', '/dev/input/js1')
        self.maxLinear_x = rospy.get_param('~maxLinear_x', 0.4)
        self.maxLinear_y = rospy.get_param('~maxLinear_y', 0.4)
        self.maxAngular_z = rospy.get_param('~maxAngular_z', 1.5)
        self.joystick_mode = rospy.get_param('~joystick_mode', JS_MODE_2)
        
        # 创建发布者
        self.cmd_vel_pub = rospy.Publisher('cmd_vel', Twist, queue_size=1000)
        
        # 打开摇杆设备
        try:
            self.joystick_fd = os.open(self.joystick_device, os.O_RDONLY | os.O_NONBLOCK)
            rospy.loginfo("Open joystick device success!")
        except OSError as e:
            rospy.logerr(f"Failed to open joystick device {self.joystick_device}: {e}")

    def publish_joystick_event(self):
        """
        主循环：持续读取摇杆事件并发布速度命令
        
        以20Hz频率运行，读取摇杆设备数据，解析事件类型（轴或按钮），
        更新摇杆状态，处理按钮事件，并计算发布速度命令
        """
        rate = rospy.Rate(20)  # 20Hz
        
        while not rospy.is_shutdown():
            try:
                # 读取摇杆事件数据 (Linux摇杆事件格式: time(4) + value(4) + type(1) + number(1))
                data = os.read(self.joystick_fd, 8)
                
                if len(data) == 8:
                    # 解析事件数据
                    js_time, js_value, js_type, js_number = struct.unpack('<IhBB', data)
                    
                    # 清除初始化标志位
                    js_type &= ~JS_EVENT_INIT
                    
                    # 处理轴向事件
                    if js_type == JS_EVENT_AXIS:
                        if js_number == 0:
                            self.leftHorizontal = js_value
                        elif js_number == 1:
                            self.leftVertical = js_value
                        elif js_number == 2:
                            self.rightHorizontal = js_value
                        elif js_number == 3:
                            self.rightVertical = js_value
                    
                    # 处理按钮事件
                    elif js_type == JS_EVENT_BUTTON and js_value == 1:  # 按钮按下
                        self.handle_button_press(js_number)
                        
                        rospy.loginfo(
                            f"Button {js_number} pressed - maxLinear_x: {self.maxLinear_x:.2f}, "
                            f"maxAngular_z: {self.maxAngular_z:.2f}"
                        )

            except OSError:
                # 非阻塞读取可能返回错误，继续循环
                pass
            
            # 计算并发布速度命令
            self.calculate_and_publish_velocity()
            
            rate.sleep()

    def handle_button_press(self, button_number):
        """
        处理按钮按下事件
        
        根据当前摇杆模式（JS_MODE_1或JS_MODE_2），通过按钮调节最大线速度和角速度
        
        Args:
            button_number (int): 按下的按钮编号
        """
        if self.joystick_mode == JS_MODE_1:
            # 模式1：红色LED不亮时的按钮映射
            if button_number == 6:
                self.maxLinear_x += 0.1
            elif button_number == 8:
                if self.maxLinear_x > 0.1:
                    self.maxLinear_x -= 0.1
            elif button_number == 7:
                self.maxAngular_z += 0.1
            elif button_number == 9:
                if self.maxAngular_z > 0.1:
                    self.maxAngular_z -= 0.1
        elif self.joystick_mode == JS_MODE_2:
            # 模式2：红色LED亮时的按钮映射
            if button_number == 8:
                self.maxLinear_x += 0.1
            elif button_number == 6:
                if self.maxLinear_x > 0.1:
                    self.maxLinear_x -= 0.1
            elif button_number == 9:
                self.maxAngular_z += 0.1
            elif button_number == 7:
                if self.maxAngular_z > 0.1:
                    self.maxAngular_z -= 0.1

    def calculate_and_publish_velocity(self):
        """
        计算速度并发布Twist消息
        
        根据左右摇杆的水平和垂直位置计算线速度(x,y)和角速度(z)，
        应用死区处理和方向调整逻辑，然后发布到cmd_vel话题
        """
        vel_msg = Twist()
        
        # 根据摇杆值计算线速度和角速度
        vel_msg.linear.y = (self.maxLinear_y / 32767) * self.leftHorizontal * (-1)
        vel_msg.linear.x = (self.maxLinear_x / 32767) * self.leftVertical * (-1)
        
        # 设置死区，小值归零
        if -0.09 < vel_msg.linear.x < 0.09:
            vel_msg.linear.x = 0
        
        # 根据前进/后退方向调整转向方向
        if vel_msg.linear.x > 0:
            vel_msg.angular.z = (self.maxAngular_z / 32767) * self.rightHorizontal * (-1)
        else:
            vel_msg.angular.z = (self.maxAngular_z / 32767) * self.rightHorizontal * (1)
        
        # 发布速度命令
        self.cmd_vel_pub.publish(vel_msg)

    def __del__(self):
        """
        析构函数：关闭设备
        
        在对象销毁时关闭摇杆设备文件描述符，释放资源
        """
        if hasattr(self, 'joystick_fd') and self.joystick_fd != -1:
            os.close(self.joystick_fd)


def main():
    """
    主函数：启动摇杆控制器节点
    
    初始化ROS节点，创建EprobotJoy实例并开始主循环，
    处理ROS中断和键盘中断异常
    """
    rospy.init_node('joy_controller', anonymous=True)
    rospy.loginfo(" joy controller node start!")
    
    eprobot_joystick = EprobotJoy()
    
    try:
        eprobot_joystick.publish_joystick_event()
    except rospy.ROSInterruptException:
        rospy.loginfo("ROS Interrupt Exception caught")
    except KeyboardInterrupt:
        rospy.loginfo("Keyboard Interrupt caught")


if __name__ == '__main__':
    main()