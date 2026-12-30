#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@file        : yolo_sign_audio_player.py
@brief       : Subscribe to /yolo_sign and play corresponding WAV files.
@note        : WAV files are expected in wav_dir (default: current directory).
On the ROS car, the path is:
/home/epaicar/talos_ws/src/xf_mic_asr_offline_circle/feedback_voice
"""
import os
import subprocess
import threading
import rospy
from e2e.msg import YoloSign

class YoloSignAudioPlayer:
    def __init__(self):
        self.topic = rospy.get_param("~topic", "/yolo_sign")
        self.wav_dir = rospy.get_param(
            "~wav_dir",
            "/home/epaicar/talos_ws/src/xf_mic_asr_offline_circle/feedback_voice",
        )
        self.use_aplay = rospy.get_param("~use_aplay", True)
        self.cooldown_sec = float(rospy.get_param("~cooldown_sec", 0.0))
        
        self._last_play_time = {}
        # 用于记录每种标志是否已经播放过
        self._played_once = {}
        
        self._wav_map = {
            "crossing_walk": "0_crossing_walk.wav",
            "limit": "1_limit.wav",
            "remove_limit": "2_remove_limit.wav",
            "right": "3_right.wav",
            "red": "4_red_light.wav",
            "green": "5_green_light.wav",
            "switch": "6_switch.wav",
            "warning": "7_warning.wav",
            "left": "8_left.wav",
            "person": "9_person.wav",
            "red_cone": "10_red_cone.wav",
        }
        
        rospy.Subscriber(self.topic, YoloSign, self._on_sign, queue_size=10)
        rospy.loginfo("Audio player listening on %s, wav_dir=%s", self.topic, self.wav_dir)

    def _on_sign(self, msg):
        sign_type = msg.sign_type.strip()
        if not sign_type:
            return

        # 如果当前标志已经播放过，直接返回
        if self._played_once.get(sign_type, False):
            return

        # ================= 新增逻辑开始 =================
        # 限制条件：如果是红灯(red)，必须在 limit 和 remove_limit 都播放过后才允许播放
        if sign_type == "red":
            limit_played = self._played_once.get("limit", False)
            remove_limit_played = self._played_once.get("remove_limit", False)
            
            if not (limit_played and remove_limit_played):
                # 条件未满足，跳过本次红绿灯播报，且不标记红绿灯为已播报
                return
        # switch/red_cone 不依赖识别触发，统一由 green/warning 播放后链式触发
        if sign_type in ("switch", "red_cone"):
            return
        # ================= 新增逻辑结束 =================

        # 冷却时间逻辑
        if self.cooldown_sec > 0.0:
            last_time = self._last_play_time.get(sign_type)
            now = rospy.Time.now()
            if last_time is not None and (now - last_time).to_sec() < self.cooldown_sec:
                return
            self._last_play_time[sign_type] = now

        wav_file = self._wav_map.get(sign_type)
        if not wav_file:
            rospy.logwarn("No WAV mapping for sign_type=%s", sign_type)
            return
            
        wav_path = os.path.join(self.wav_dir, wav_file)
        if not os.path.isfile(wav_path):
            rospy.logwarn("WAV not found for sign_type=%s at %s", sign_type, wav_path)
            return

        # 标记该标志位已播放
        self._played_once[sign_type] = True

        delay_sec = 0.5 if sign_type == "red" else 0.0

        # 开启线程播放音频
        t = threading.Thread(target=self._play_audio, args=(sign_type, wav_path, delay_sec))
        t.daemon = True
        t.start()

    def _play_audio(self, sign_type, wav_path, delay_sec):
        try:
            if delay_sec > 0.0:
                rospy.sleep(delay_sec)
            if self.use_aplay:
                subprocess.call(["aplay", wav_path])
            else:
                subprocess.call(["paplay", wav_path])

            # 绿灯播完后 1 秒播放 switch
            if sign_type == "green":
                self._play_followup("switch", 1.0)

            # warning 播完后 1 秒播放 red_cone
            if sign_type == "warning":
                self._play_followup("red_cone", 1.0)
        except Exception as exc:
            rospy.logwarn("Failed to play audio %s: %s", wav_path, exc)

    def _play_followup(self, follow_sign, delay_sec):
        if self._played_once.get(follow_sign, False):
            return

        wav_file = self._wav_map.get(follow_sign)
        if not wav_file:
            rospy.logwarn("No WAV mapping for sign_type=%s", follow_sign)
            return

        wav_path = os.path.join(self.wav_dir, wav_file)
        if not os.path.isfile(wav_path):
            rospy.logwarn("WAV not found for sign_type=%s at %s", follow_sign, wav_path)
            return

        if delay_sec > 0.0:
            rospy.sleep(delay_sec)

        if self.use_aplay:
            subprocess.call(["aplay", wav_path])
        else:
            subprocess.call(["paplay", wav_path])

        self._played_once[follow_sign] = True

def main():
    rospy.init_node("yolo_sign_audio_player", anonymous=True)
    YoloSignAudioPlayer()
    rospy.spin()

if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
    