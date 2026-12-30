#include "eprobot_joy.h"
#include <errno.h>

eprobot_joy::eprobot_joy()
{
    joystick_fd = -1;
    leftVertical    = rightVertical  = 0;
    rightHorizontal = leftHorizontal = 0;

    ros::NodeHandle nh_private("~");
    nh_private.param<std::string>("joystick_device", joystick_device, "/dev/input/js0");
    nh_private.param<float>("maxLinear_x", maxLinear_x, 0.4);
    nh_private.param<float>("maxLinear_y", maxLinear_y, 0.4);
    nh_private.param<float>("maxAngular_z", maxAngular_z, 1.5);
    nh_private.param<int>("joystick_mode", joystick_mode, JS_MODE_1);

    ros::NodeHandle n;
    cmd_vel_pub = n.advertise<geometry_msgs::Twist>("cmd_vel", 1);

    joystick_fd = open(joystick_device.c_str(), O_RDONLY | O_NONBLOCK);
    
    if (joystick_fd < 0)
    {
        ROS_ERROR("Open joystick device failed!");
    }
    else
    {
        ROS_INFO("Open joystick device success!");
    }
}

eprobot_joy::~eprobot_joy()
{
    if (joystick_fd >= 0) {
        close(joystick_fd);
    }
}


void eprobot_joy::publish_joystick_event()
{
    ros::Rate rosSleep(20);
    while(ros::ok())
    {
        while(true)
        {
            int bytes = read(joystick_fd, &jse, sizeof(jse));
            
            if (bytes == sizeof(jse))
            {
                jse.type &= ~JS_EVENT_INIT;
                
                if (jse.type == JS_EVENT_AXIS)
                {
                    switch (jse.number)
                    {
                        case 0: this->leftHorizontal  = jse.value; break;
                        case 1: this->leftVertical    = jse.value; break;
                        case 2: this->rightHorizontal = jse.value; break;
                        case 3: this->rightVertical   = jse.value; break;
                        default: break;
                    }
                }
                
                if (jse.type == JS_EVENT_BUTTON && jse.value == JS_EVENT_BUTTON_DOWN)
                {
                    if(joystick_mode == JS_MODE_1) {
                        switch(jse.number) {
                            case 6: maxLinear_x += 0.1; break;
                            case 8: (maxLinear_x > 0.1) ? (maxLinear_x -= 0.1) : (maxLinear_x = maxLinear_x); break;
                            case 7: maxAngular_z += 0.1; break;
                            case 9: (maxAngular_z > 0.1) ? (maxAngular_z -= 0.1) : (maxAngular_z = maxAngular_z); break;
                        }
                    }
                }
            }
            else { break; }
        }


        // 1. 线速度计算（保留线性，让模型学习微动）
        vel_msg_.linear.x  = maxLinear_x / 32767.0 * leftVertical * (-1);
        vel_msg_.linear.y  = maxLinear_y / 32767.0 * leftHorizontal * (-1);

        // 2. 角速度计算（改用指数映射，以获取更多非极值）
        // 计算摇杆偏移百分比 (-1.0 到 1.0)
        float ratio = (float)rightHorizontal / 32767.0;

        /* 核心优化：使用平方映射 smooth_ratio = ratio * |ratio|
           当摇杆推到一半(0.5)时，输出仅为最大值的 0.25 (0.5*0.5)
           这能让你在物理上更容易控制 0.1 ~ 1.5 之间的中间值
        */
        float smooth_ratio = ratio * std::abs(ratio); 

        // 根据前进或后退调整转向逻辑
        if(vel_msg_.linear.x >= 0)
            vel_msg_.angular.z = maxAngular_z * smooth_ratio * (-1);
        else
            vel_msg_.angular.z = maxAngular_z * smooth_ratio * (1);


        cmd_vel_pub.publish(vel_msg_);
        rosSleep.sleep();
        ros::spinOnce();
    }
}


int main(int argc, char *argv[])
{
    ros::init(argc, argv, "joy_controller");
    ROS_INFO("[ZHAIWEIFENG] joy controller node start! ");

    eprobot_joy eprobot_joystick;
    eprobot_joystick.publish_joystick_event();
}