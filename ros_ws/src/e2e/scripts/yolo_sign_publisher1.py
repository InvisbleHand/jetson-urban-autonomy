#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@文件        : yolo_sign_publisher.py
@说明        : ROS 节点，读取 DeepStream-Yolo 识别结果文件，将交通标志类别和面积通过话题发布。
               红绿灯和行人采用独立的高频发布策略，其余标志 5 秒过滤。
"""

import rospy
from e2e.msg import YoloSign

# ---------- 常量配置 ----------
FILE_PATH = '/opt/nvidia/deepstream/deepstream-6.0/sources/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/yolosign.txt'
PUBLISH_RATE_HZ = 10
FILTER_DURATION_DEFAULT = rospy.Duration(5.0)
FILTER_DURATION_PERSON = rospy.Duration(0.5)   # 调低行人类别过滤时间，保持实时性
FILTER_DURATION_LIGHT = rospy.Duration(0.1)    # 【新增】红绿灯几乎不过滤，保证灵敏度
PERSON_STALE_DURATION = rospy.Duration(2.0)
AREA_STALE_EPSILON = 1e-3


def is_person_stale(raw_sign_type, area, now, state, stale_duration, epsilon):
    if raw_sign_type != '9':
        state['last_sign'] = raw_sign_type
        state['last_area'] = area
        state['last_change_time'] = now
        return False
    if (state['last_sign'] != raw_sign_type) or (state['last_area'] is None) or (abs(area - state['last_area']) > epsilon):
        state['last_sign'] = raw_sign_type
        state['last_area'] = area
        state['last_change_time'] = now
        return False
    return (now - state['last_change_time']) > stale_duration


def read_yolo_file(file_path):
    with open(file_path, 'r') as f:
        sign_line = f.readline().strip()
        area_line = f.readline().strip()
    return sign_line, area_line


def map_sign_type(sign_type, area):
    if sign_type == '0' and area > 2000:
        return 'crossing_walk'
    if sign_type == '1' and area > 1500:
        return 'limit'
    if sign_type == '2' and area > 3000:
        return 'remove_limit'
    if sign_type == '3' and area > 2800:
        return 'right'
    
    if sign_type == '4' and area > 3000:
        return 'red'
        
    if sign_type == '5':
        return 'green'
        
    if sign_type == '6' and area > 1300:
        return 'switch'
    if sign_type == '7' and area > 800: # 1200
        return 'warning'
    if sign_type == '8' and area > 2800:
        return 'left'
    if sign_type == '9' and area > 3000:
        return 'person'
    if sign_type == '10' and area > 100:
        return 'red_cone'
    return sign_type


def main():
    rospy.init_node('yolo_sign_publisher', anonymous=True)
    pub = rospy.Publisher('/yolo_sign', YoloSign, queue_size=10)
    rate = rospy.Rate(PUBLISH_RATE_HZ)

    # 清空上次残留信息
    with open(FILE_PATH, 'w') as f:
        f.write('\n')

    # 记录各类别上次发布时刻
    last_pub_time = {}
    
    person_stale_state = {
        'last_sign': None,
        'last_area': None,
        'last_change_time': rospy.Time.now(),
    }
    rospy.loginfo('YOLO 识别发布节点启动，监听文件: %s', FILE_PATH)
    
    while not rospy.is_shutdown():
        try:
            sign_line, area_line = read_yolo_file(FILE_PATH)
        except Exception as e:
            rospy.logwarn('读取 YOLO 文件失败: %s', e)
            rate.sleep()
            continue

        # 仅当读取到有效内容时才考虑发布
        if sign_line and area_line:
            try:
                area = float(area_line)
                sign_type = sign_line
                now = rospy.Time.now()
                
                # person 静态帧判断
                if is_person_stale(sign_type, area, now, person_stale_state, PERSON_STALE_DURATION, AREA_STALE_EPSILON):
                    rate.sleep()
                    continue
                    
                # 转换类型
                sign_type = map_sign_type(sign_type, area)
                
            except ValueError:
                rospy.logwarn('YOLO 文件内容格式错误: sign="%s", area="%s"', sign_line, area_line)
                rate.sleep()
                continue
                
            # 如果转换后变成了未识别的原始数字（如面积不够），则不发布
            if sign_type in ['4', '0', '1', '3', '6', '7', '8']:
                rate.sleep()
                continue

            last_time = last_pub_time.get(sign_type)
            
            # 【核心修改点 3】：重新规划不同标志的发布频率限制
            # 1. 红绿灯：高频实时发布，近乎无过滤
            if sign_type in ('red', 'green'):
                if last_time is None or (now - last_time) > FILTER_DURATION_LIGHT:
                    msg = YoloSign(sign_type=sign_type, area=area, stamp=now)
                    pub.publish(msg)
                    last_pub_time[sign_type] = now
                    rospy.loginfo('【红绿灯信号】发布: %s, 面积: %.2f', sign_type, area)
            
            # 2. 行人：中高频发布
            elif sign_type == 'person':
                if last_time is None or (now - last_time) > FILTER_DURATION_PERSON:
                    msg = YoloSign(sign_type=sign_type, area=area, stamp=now)
                    pub.publish(msg)
                    last_pub_time[sign_type] = now
                    rospy.loginfo('【行人信号】发布: %s, 面积: %.2f', sign_type, area)
            
            # 3. 其它常规交通标志：5 秒过滤一次，防止动作频繁触发
            else:
                if last_time is None or (now - last_time) > FILTER_DURATION_DEFAULT:
                    msg = YoloSign(sign_type=sign_type, area=area, stamp=now)
                    pub.publish(msg)
                    last_pub_time[sign_type] = now
                    rospy.loginfo('【常规标志】发布: %s, 面积: %.2f', sign_type, area)

        rate.sleep()

    rospy.loginfo('YOLO 发布节点退出')


if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass