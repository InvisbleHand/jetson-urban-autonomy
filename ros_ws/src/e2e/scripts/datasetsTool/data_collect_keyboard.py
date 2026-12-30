#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import cv2
import os
import threading
import queue as Queue
from geometry_msgs.msg import Twist

class DataCollector:
    def __init__(self):
        rospy.init_node('data_collector', anonymous=True)

        self.save_dir = "collected_datasets"
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not self.cap.isOpened():
            rospy.logerr("无法打开摄像头")
            exit(0)

        self.angular_z = 0.0
        self.index = 0
        self.is_running = True

        self.image_queue = Queue.Queue(maxsize=50)
        self.save_thread = threading.Thread(target=self.save_image_worker)
        self.save_thread.daemon = True
        self.save_thread.start()

        rospy.Subscriber("/cmd_vel", Twist, self.cmd_vel_callback)
        rospy.loginfo("数据采集节点启动成功，按 'e' 键退出")

    def cmd_vel_callback(self, msg):
        self.angular_z = msg.angular.z

    def save_image_worker(self):
        """后台线程，专门用于处理耗时的写磁盘操作"""
        while self.is_running or not self.image_queue.empty():
            try:
                filename, frame = self.image_queue.get(timeout=1.0)
                save_path = os.path.join(self.save_dir, filename)
                
                cv2.imwrite(save_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                
                self.image_queue.task_done()
            except Queue.Empty:
                pass

    def run(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            ret, frame = self.cap.read()
            if not ret:
                rospy.logwarn("无法读取图像")
                continue

            # 显示窗口
            cv2.imshow("Data Collector", frame)
            if cv2.waitKey(1) & 0xFF == ord('e'):
                rospy.loginfo("检测到 'e' 键，准备退出...")
                break

            filename = "{:d}_{:.4f}.jpg".format(self.index, self.angular_z)
            if not self.image_queue.full():
                self.image_queue.put((filename, frame.copy()))
                self.index += 1
            else:
                rospy.logwarn("写入队列已满，跳过此帧！说明磁盘写入速度跟不上10Hz")

            rate.sleep()

        self.is_running = False
        rospy.loginfo("等待后台图片保存完成...")
        self.save_thread.join()
        self.cap.release()
        cv2.destroyAllWindows()
        rospy.loginfo("安全退出")

if __name__ == "__main__":
    main = DataCollector()
    main.run()