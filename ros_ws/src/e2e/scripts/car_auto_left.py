#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
功能概述：
- 使用摄像头采集图像，通过 TensorRT 推理得到角速度（angular.z），并发布到 /cmd_vel 控制机器人运动。
- 订阅 /yolo_sign（YoloSign）话题。
- 【更新特性】：
  1. remove_limit 正常跑完 1.7s 的三段式动作。
  2. 动作结束后正常行驶时，若识别到红灯，触发 0.5s 的推理巡线滑行缓冲（贴近停止线），随后完全刹死。
  3. 无论在红灯滑行期还是完全刹死死等期，只要手动展示 green，立刻无缝清除红灯锁定，恢复正常行驶。
"""
import threading
import queue
import rospy
from geometry_msgs.msg import Twist
from e2e.msg import YoloSign
import cv2, numpy as np, tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
from collections import deque


# ---------- 配置 ----------
ENGINE_PATH  = rospy.get_param('~engine_path', 'model/e2e_simplified_fp16.engine')
CAMERA_INDEX = rospy.get_param('~camera_index', 0)
INPUT_SHAPE  = (1, 3, 120, 160)
# ---------------------------

class CameraCapture(threading.Thread):
    def __init__(self, index):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(index)
        self.lock = threading.Lock()  
        self.frame = None
        self.running = True

    def run(self):
        while self.running:
            ret, frm = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frm
            else:
                rospy.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return self.frame

    def stop(self):
        self.running = False
        self.cap.release()

class AsyncPublisher(threading.Thread):
    def __init__(self, topic, msg_type, queue_size=1):
        super().__init__(daemon=True)
        self.publisher = rospy.Publisher(topic, msg_type, queue_size=queue_size)
        self.queue = queue.Queue(maxsize=5)
        self.running = True

    def run(self):
        while self.running and not rospy.is_shutdown():
            try:
                msg = self.queue.get(timeout=0.1)
                self.publisher.publish(msg)
            except queue.Empty:
                continue

    def send(self, msg):
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
        self.queue.put_nowait(msg)

    def stop(self):
        self.running = False

class MotionController:
    def __init__(self):
        rospy.init_node('motion_controller_node', anonymous=False)
        rospy.loginfo("Loading TensorRT engine from %s ...", ENGINE_PATH)

        self.sign_queue = deque()
        self.current_action = None
        self.current_sign = None
        self.prev_processed_sign = None
        self.action_start_time = 0.0
        self.action_duration = 0.0
        
        self.limit_handled = False
        self.crosswalk_handled = False
        
        self.red_processed = False
        self.red_active = False
        self.last_clear_time = 0.0
        
        self.interrupted_action = None
        self.interrupted_sign = None
        self.interrupted_duration = None
        
        self.green_handled = False
        self.person_delay_active = False
        self.person_delay_start_time = None
        self.person_delay_current_motion = None
        self.person_delay_motions = self.generate_example_person_delay()
        self.person_hold_duration = 2.0
        self.person_hold_until = 0.0

        # 业务状态变量
        self.speed_limit_active = False     
        self.pending_red = False            
        self.green_ever_detected = False    

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        with open(ENGINE_PATH, 'rb') as f, trt.Runtime(TRT_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        rospy.loginfo("TensorRT engine loaded.")
        self.context = self.engine.create_execution_context()

        self.host_in = cuda.pagelocked_empty(INPUT_SHAPE, dtype=np.float32, mem_flags=cuda.host_alloc_flags.DEVICEMAP)
        self.devptr_in = self.host_in.base.get_device_pointer()
        self.host_out = cuda.pagelocked_empty((1,), dtype=np.float32, mem_flags=cuda.host_alloc_flags.DEVICEMAP)
        self.devptr_out = self.host_out.base.get_device_pointer()
        self.stream = cuda.Stream()

        self.async_pub = AsyncPublisher('/cmd_vel', Twist)
        self.async_pub.start()
        rospy.Subscriber('/yolo_sign', YoloSign, self.sign_callback)

        self.cam_thread = CameraCapture(CAMERA_INDEX)
        self.cam_thread.start()

        self.default_linear_speed = rospy.get_param('~default_linear_speed', 0.35)
        self.slow_linear_speed    = rospy.get_param('~slow_linear_speed', 0.18) 
        self.stop1_duration       = rospy.get_param('~stop1_duration', 1.0)
        self.stop_duration_person = rospy.get_param('~stop_duration_person', 1.5)
        self.slow_duration        = rospy.get_param('~slow_duration', 40.0)
        self.angular_scale        = rospy.get_param('~angular_scale', 1.5)
        self.green_turn_duration  = 0.4

        self.rate = rospy.Rate(30)

        self.init_motions = deque([
           {"duration": 0.6, "linear": 0.0, "angular": 0.0},
           {"duration": 1.0, "linear": 0.35, "angular": 0.0},
           {"duration": 1.2, "linear": 0.3, "angular": 1.81},
           {"duration": 0.73, "linear": 0.3, "angular": 0.0},

           {"duration": 1.17, "linear": 0.32, "angular": -1.45},

           {"duration": 0.2, "linear": 0.2, "angular": 0.0},
           {"duration": 0.8, "linear": 0.32, "angular": -1.4}, 

           {"duration": 0.5, "linear": 0.3, "angular": 0.0},
           {"duration": 1.1, "linear": 0.35, "angular": -1.6}, # 1.0 0.35 -1.4

        #    {"duration": 0.2, "linear": 0.2, "angular": 0.0},
           {"duration": 1.4, "linear": 0.32, "angular": 1.80},
           {"duration": 0.25, "linear": 0.32, "angular": 0.0},
           {"duration": 2, "linear": 0.0, "angular": 0.0}
        ])
        self.init_start_time = None
        self.initializing = True

    def generate_example_person_delay(self):
        return deque([
            {"duration": 0.5, "linear": 0.0, "angular": 0.0}
        ])

    def clear_sign_file(self):
        path = '/opt/nvidia/deepstream/deepstream-6.0/sources/DeepStream-Yolo/nvdsinfer_custom_impl_Yolo/yolosign.txt'
        try:
            with open(path, 'w'): pass
            rospy.loginfo("Cleared sign file: %s", path)
        except Exception as e:
            rospy.logerr("Failed to clear sign file %s: %s", path, e)

    def safe_clear_sign_file(self):
        now_ts = rospy.get_time()
        if self.red_active or self.current_action == 'slow':
            return
        if now_ts - self.last_clear_time < 0.8:
            return
        self.clear_sign_file()
        self.last_clear_time = now_ts

    def sign_callback(self, msg):
        sign_type = msg.sign_type.strip()

        # 1. 绿灯最高优先级判定（手动展示绿灯响应）
        if sign_type == 'green':
            rospy.loginfo("Manual Green Detected! Releasing RED light lock.")
            self.green_ever_detected = True  
            self.pending_red = False         

            if self.current_action is not None and self.current_action != 'green_turn':
                self.interrupted_action = self.current_action
                self.interrupted_sign = self.current_sign
                self.interrupted_duration = self.action_duration - (rospy.get_time() - self.action_start_time)
            
            # 如果此时正处于红灯控制状态（无论是在 0.5s 滑行期，还是刹死状态，都立刻解锁恢复）
            if self.red_active or self.current_action == 'red_stop':
                self.red_active = False
                self.green_handled = True
                self.safe_clear_sign_file()
                self.current_action = None
                self.current_sign = None
                
            self.current_action = 'green_turn'
            self.current_sign = 'green'
            self.action_duration = self.green_turn_duration
            self.action_start_time = rospy.get_time()
            self.safe_clear_sign_file()
            return

        if sign_type == 'red' and self.green_ever_detected:
            return

        # 2. 识别到 remove_limit
        if sign_type == 'remove_limit':
            rospy.loginfo("Remove limit detected! Resetting variables and entering 3-stage action.")
            self.speed_limit_active = False 
            
            if self.pending_red:
                self.pending_red = False
            
            self.current_action = 'action_remove_limit'
            self.current_sign = 'remove_limit'
            self.action_duration = 1.0 + 2.0 # 1.9
            self.action_start_time = rospy.get_time()
            self.prev_processed_sign = sign_type
            self.safe_clear_sign_file()
            return
 
        # 3. 红灯主动抢占限速判定
        if self.red_active:
            if sign_type == 'limit' and not self.limit_handled:
                rospy.loginfo("Limit sign detected during RED stop! Prioritizing speed limit.")
                self.red_active = False
                self.pending_red = True
                self.speed_limit_active = True
            else:
                return 

        # 触发限速开始
        if sign_type == 'limit' and not self.limit_handled:
            self.speed_limit_active = True

        if sign_type == 'red':
            if self.speed_limit_active:
                rospy.loginfo("RED light detected but SPEED LIMIT phase is active. Deferring red stop.")
                self.pending_red = True
                return
            else:
                if self.current_action is not None and self.current_action != 'red_stop':
                    self.interrupted_action = self.current_action
                    self.interrupted_sign = self.current_sign
                    self.interrupted_duration = self.action_duration - (rospy.get_time() - self.action_start_time)
                
                self.current_action = 'red_stop'
                self.current_sign = 'red'
                self.red_active = True
                self.red_processed = True
                self.action_start_time = rospy.get_time()
                self.action_duration = 1.6
                return

        # 行人控制
        if sign_type == 'person':
            rospy.loginfo("Person detected.")
            if self.current_action != 'person':
                if self.current_action is not None:
                    self.interrupted_action = self.current_action
                    self.interrupted_sign = self.current_sign
                    self.interrupted_duration = self.action_duration - (rospy.get_time() - self.action_start_time)
                
                self.current_action = 'person'
                self.current_sign = 'person'
                self.action_start_time = rospy.get_time()
                self.action_duration = self.stop_duration_person
            else:
                self.action_start_time = rospy.get_time()
                self.safe_clear_sign_file()
                
            stop_twist = Twist()
            self.async_pub.send(stop_twist)
            return

        # warning 左转 1s
        if sign_type == 'warning':
            rospy.loginfo("Warning detected. Turning left for 1s.")
            if self.current_action is not None:
                self.interrupted_action = self.current_action
                self.interrupted_sign = self.current_sign
                self.interrupted_duration = self.action_duration - (rospy.get_time() - self.action_start_time)

            self.current_action = 'warning_turn'
            self.current_sign = 'warning'
            self.action_start_time = rospy.get_time()
            self.action_duration = 1.0
            self.safe_clear_sign_file()
            return

        if sign_type == 'limit' and self.limit_handled:
            return
        if sign_type == 'crossing_walk' and self.crosswalk_handled:
            return

        rospy.loginfo("Queued sign: %s", sign_type)
        self.sign_queue.append(sign_type)

    def preprocess(self, frame):
        img = cv2.resize(frame, (INPUT_SHAPE[3], INPUT_SHAPE[2]))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        arr = hsv.astype(np.float32) * (1.0 / 255.0)
        self.host_in[:] = arr.transpose(2, 0, 1)[None, ...]

    def infer_trt(self):
        self.context.execute_async_v2([int(self.devptr_in), int(self.devptr_out)], self.stream.handle)
        self.stream.synchronize()
        raw_ang_z = float(self.host_out[0])
        return raw_ang_z * self.angular_scale

    def spin(self):
        while not rospy.is_shutdown():
            twist = Twist()
            now = rospy.get_time()

            # 红灯死等拦截器（只有当 1.0s 滑行结束、彻底进入完全静止状态时触发）
            if self.red_active and self.current_action != 'red_stop':
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.async_pub.send(twist)
                
                last_loop_time = getattr(self, '_last_loop_time', now)
                delta_t = now - last_loop_time
                if self.person_delay_start_time is not None:
                    self.person_delay_start_time += delta_t
                if self.init_start_time is not None:
                    self.init_start_time += delta_t
                
                self._last_loop_time = now
                self.rate.sleep()
                continue 

            # 行人倒计时优先
            if self.current_action == 'person':
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.async_pub.send(twist)
                
                last_loop_time = getattr(self, '_last_loop_time', now)
                delta_t = now - last_loop_time
                if self.person_delay_start_time is not None:
                    self.person_delay_start_time += delta_t
                if self.init_start_time is not None:
                    self.init_start_time += delta_t
                self._last_loop_time = now
                
                elapsed = now - self.action_start_time
                if elapsed >= self.action_duration:
                    rospy.loginfo("Person stop completed.")
                    self.safe_clear_sign_file()
                    self.current_action = None
                    self.current_sign = None
                    self.person_hold_until = now + self.person_hold_duration
                    
                    if self.green_handled:
                        self.person_delay_active = True
                        self.person_delay_current_motion = None
                    elif self.interrupted_action:
                        self.current_action = self.interrupted_action
                        self.current_sign = self.interrupted_sign
                        self.action_duration = self.interrupted_duration
                        self.action_start_time = rospy.get_time()
                        self.interrupted_action = None
                        self.interrupted_sign = None
                        self.interrupted_duration = None

                self.rate.sleep()
                continue

            self._last_loop_time = now

            # ---------- person_delay ----------
            if self.person_delay_active:
                if not self.person_delay_current_motion and self.person_delay_motions:
                    self.person_delay_current_motion = self.person_delay_motions.popleft()
                    self.person_delay_start_time = now

                if self.person_delay_current_motion:
                    elapsed_delay = now - self.person_delay_start_time
                    if elapsed_delay < self.person_delay_current_motion['duration']:
                        twist.linear.x = self.person_delay_current_motion['linear']
                        twist.angular.z = self.person_delay_current_motion['angular']
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.person_delay_current_motion = None
                        continue
                else:
                    if not self.person_delay_motions:
                        rospy.loginfo("Person delay trajectory completed.")
                        self.person_delay_active = False
                        self.green_handled = False
                        if self.interrupted_action:
                            self.current_action = self.interrupted_action
                            self.current_sign = self.interrupted_sign
                            self.action_duration = self.interrupted_duration
                            self.action_start_time = rospy.get_time()
                            self.interrupted_action = None
                            self.interrupted_sign = None
                            self.interrupted_duration = None
                        continue

            # ---------- 初始化动作序列 ----------
            if self.initializing:
                if self.init_motions:
                    current_motion = self.init_motions[0]
                    if self.init_start_time is None:
                        self.init_start_time = now
                    elapsed = now - self.init_start_time
                    if elapsed < current_motion['duration']:
                        twist.linear.x = current_motion['linear']
                        twist.angular.z = current_motion['angular']
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.init_motions.popleft()
                        self.init_start_time = None
                        continue
                else:
                    self.initializing = False

            # ---------- 从标志队列取新任务 ----------
            if self.current_action is None and self.sign_queue:
                priority_sign = None
                for sign_type in ('remove_limit',):
                    if sign_type in self.sign_queue:
                        priority_sign = sign_type
                        self.sign_queue.remove(sign_type)
                        break
                sign = priority_sign if priority_sign else self.sign_queue.popleft()

                if sign == 'remove_limit' and self.limit_handled:
                    action = 'action_remove_limit'; duration = 0.95 + 1.6 
                elif sign == 'limit':
                    action = 'delay_limit'; duration = 0.01
                    self.limit_handled = True
                elif sign == 'crossing_walk' and not self.crosswalk_handled:
                    action = 'stop1'; duration = self.stop1_duration
                else:
                    continue
                self.current_action = action
                self.current_sign = sign
                self.action_duration = duration
                self.action_start_time = now

            # ---------- 处理当前高层动作 ----------
            if self.current_action:
                elapsed = now - self.action_start_time
                
                if self.current_action == 'red_stop':
                    if elapsed < 0.5:
                        twist.linear.x = self.default_linear_speed
                        twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    elif elapsed < 0.72:
                        twist.linear.x = 0.3
                        twist.angular.z = -1.2
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    elif elapsed < self.action_duration:
                        twist.linear.x = 0.3
                        twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.current_action = None
                        self.current_sign = None
                        stop_twist = Twist()
                        self.async_pub.send(stop_twist)
                        continue

                # 三段式恢复运动
                if self.current_action == 'action_remove_limit':
                    if elapsed < 0.7: # 0.65
                        frame = self.cam_thread.get_frame()
                        if frame is not None:
                            self.preprocess(frame)
                            ang_z = self.infer_trt()
                            twist.linear.x = self.default_linear_speed
                            twist.angular.z = ang_z
                        else:
                            twist.linear.x = twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    if elapsed < 1.0:
                        twist.linear.x = 0.22   
                        twist.angular.z = -1.7
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    elif elapsed < 1.85:   # 1.75
                        twist.linear.x = 0.2
                        twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    elif elapsed < self.action_duration: 
                        twist.linear.x = 0.2  
                        twist.angular.z = -1.62 # -1.68
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        rospy.loginfo("3-stage remove limit action fully completed.")
                        self.current_action = None
                        self.current_sign = None
                        continue

                # delay_limit
                if self.current_action == 'delay_limit':
                    if elapsed < self.action_duration:
                        frame = self.cam_thread.get_frame()
                        if frame is not None:
                            self.preprocess(frame)
                            ang_z = self.infer_trt()
                            twist.linear.x = self.default_linear_speed
                            twist.angular.z = ang_z
                        else:
                            twist.linear.x = twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.current_action = 'slow'
                        self.action_duration = self.slow_duration
                        self.action_start_time = now
                        continue

                # stop1
                if self.current_action in ('stop1',):
                    if elapsed < self.action_duration:
                        twist.linear.x = twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.safe_clear_sign_file()
                        self.prev_processed_sign = self.current_sign
                        if self.current_sign == 'crossing_walk':
                            self.crosswalk_handled = True
                        self.current_action = None
                        self.current_sign = None
                        continue

                # warning_turn
                if self.current_action == 'warning_turn':
                    if elapsed < self.action_duration:
                        twist.linear.x = 0.0
                        twist.angular.z = 1.3
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.current_action = None
                        self.current_sign = None
                        continue

                # green_turn
                if self.current_action == 'green_turn':
                    if elapsed < 0.45:   # 0.2 
                        twist.linear.x = 0.2
                        twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    elif elapsed < 0.9: # 0.6
                        twist.linear.x = 0.0
                        twist.angular.z = -1.6 # -1.2
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.current_action = None
                        self.current_sign = None
                        if self.interrupted_action:
                            self.current_action = self.interrupted_action
                            self.current_sign = self.interrupted_sign
                            self.action_duration = self.interrupted_duration
                            self.action_start_time = rospy.get_time()
                            self.interrupted_action = None
                            self.interrupted_sign = None
                            self.interrupted_duration = None
                        continue

                # slow
                if self.current_action == 'slow':
                    if elapsed < 0.3:
                        twist.linear.x = 0.3
                        twist.angular.z = 0.0
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    if elapsed < self.action_duration:
                        frame = self.cam_thread.get_frame()
                        if frame is not None:
                            self.preprocess(frame)
                            ang_z = self.infer_trt()
                        else:
                            ang_z = 0.0
                        twist.linear.x = self.slow_linear_speed
                        twist.angular.z = ang_z
                        self.async_pub.send(twist)
                        self.rate.sleep()
                        continue
                    else:
                        self.safe_clear_sign_file()
                        self.prev_processed_sign = self.current_sign
                        self.current_action = None
                        self.current_sign = None
                        continue

            # ---------- 默认正常行驶逻辑 ----------
            if now < self.person_hold_until:
                twist.linear.x = twist.angular.z = 0.0
                self.async_pub.send(twist)
                self.rate.sleep()
                continue
            
            frame = self.cam_thread.get_frame()
            if frame is None:
                self.rate.sleep()
                continue

            try:
                self.preprocess(frame)
                ang_z = self.infer_trt()  

                if abs(ang_z) > 0.4:           
                    twist.linear.x = 0.16    
                else:
                    twist.linear.x = self.default_linear_speed 
                    
                twist.angular.z = ang_z
            except Exception as e:
                rospy.logerr("推理或发布失败: %s", e)
                twist.linear.x = twist.angular.z = 0.0

            self.async_pub.send(twist)
            self.rate.sleep()

    def shutdown(self):
        self.cam_thread.stop()
        self.async_pub.stop()

if __name__ == '__main__':
    node = MotionController()
    try:
        node.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        node.shutdown()