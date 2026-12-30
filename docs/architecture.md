# 技术架构与工程设计深度说明

本文档补充记录 `jetson-urban-autonomy` 在硬件部署、感知-规控接口、模型优化及实车调试中的关键设计权衡与后续演进方向。

---

## 1. 硬件与传感器分工

系统运行于 **TLS-EPACAR（NVIDIA Jetson, Ubuntu 18.04 aarch64, MAXN 性能模式, ROS Melodic）**：

- **前视深度相机 RGB 通道（`/dev/video1`, 640×480@30fps）**：安装视野偏高，专用于 DeepStream-YOLOv5 远距识别 11 类城市交通标识（`crossing_walk`、`limit`、`remove_limit`、`right`、`red`、`green`、`switch`、`warning`、`left`、`person`、`red_cone`）。
- **外置 USB 广角摄像头（`/dev/video0`）**：俯视近场路面，专用于 `AutoDriveNet` 端到端车道线巡线（下采样至 `160×120` HSV 输入），避免标志视野与车道视野互相干扰。
- **底盘执行接口**：通过 ROS `/cmd_vel`（`geometry_msgs/Twist`）控制线速度 `linear.x` 与角速度 `angular.z`，经底层串口节点下发至底盘控制器。
- **语音与交互模块**：支持环形 6 麦阵列离线语音交互及 `aplay`/`paplay` 事件驱动异步语音播报。

---

## 2. DeepStream-YOLOv5 感知链路与 C++ 插件定制

### 2.1 模型训练与转换链路
1. **数据集采集与标注**：使用前视相机实拍 11 类城市标志，按 8:2 划分训练集/验证集，训练约 160 epochs。
2. **关键排坑（方向语义保护）**：在 YOLOv5 超参文件 `hyp.scratch.yaml` 中将 `fliplr` 设为 `0.0`，禁止随机水平翻转，避免左转/右转标志标签与视觉特征错配。
3. **权重导出与构建**：通过 `gen_wts_yoloV5.py` 将 `best.pt` 转换为 `.cfg` 与 `.wts`，部署至 DeepStream 6.0 后首次启动自动编译生成 TensorRT Engine（`batch-size=1`，`nms-iou-threshold=0.45`）。

### 2.2 C++ 后处理插件（`nvdsparsebbox_Yolo.cpp`）
在 `NvDsInferParseCustomYolo` 解码各尺度 YOLO 输出张量后，新增置信度过滤与面积导出逻辑：
- 过滤高置信度检测框：`i.detectionConfidence >= 0.8`
- 计算目标像素面积：`area = i.width * i.height`，作为无深度对齐条件下的**单目近场距离代理**
- 写入跨进程共享文件 `yolosign.txt`（源码中亦保留 `mmap` 共享内存方案原型），供 ROS 桥接节点 `yolo_sign_publisher1.py` 轮询解析。

### 2.3 感知桥接滤波策略（`yolo_sign_publisher1.py`）
针对单帧检测抖动与远距误触发，桥接节点以 `10 Hz` 实现了三层防护：
1. **按类面积距离阈值**：例如 `crossing_walk > 2000`、`limit > 1500`、`remove_limit > 3000`、`red > 3000`、`person > 3000`，确保进入有效执行距离再触发规控动作；`green` 不设面积硬阈值以保证手动切换绿灯瞬时响应。
2. **分级防抖发布频率**：
   - 红绿灯（`red`/`green`）：`0.1s` 高频实时透传，保证启停灵敏度；
   - 行人（`person`）：`0.5s` 中高频透传，保障紧急避障安全；
   - 常规标志：`5.0s` 冷却过滤，避免同一标志重复入队。
3. **行人静态帧滞留保护（`is_person_stale`）**：当 `person`（ID `9`）面积连续 `2.0s` 变化小于 `1e-3` 时，判定为文件残留静态帧并抑制重复触发，防止车辆死锁原地。

---

## 3. 端到端视觉巡线（E2E）与边缘加速

### 3.1 数据工程与 C++ 手柄平滑优化
- **双模式采集**：支持 PS2 手柄遥操作采集（`data_collect_keyboard.py`）与预设时间-速度段程序轨迹采集（`data_collect_program.py`），文件名编码 `index_angularZ.jpg`。
- **C++ 手柄平方响应曲线（`eprobot_joy.cpp`）**：针对线性摇杆易导致采集数据呈两端极值分布的问题，将转向映射改为 `smooth_ratio = ratio * |ratio|`，使摇杆中段行程获得更精细的角速度分辨率，提升端到端回归平滑度。
- **HSV 亮度数据增强（`dataset_processor.py`）**：将原始图像统一缩放至 `160×120`，在 HSV 空间的 V 通道上以 `[0.5, 1.5]` 均匀生成 5 倍亮度样本，提升室内/展厅灯光变化下的巡线泛化能力。

### 3.2 `AutoDriveNet` 与 TensorRT FP16 推理优化
- **网络结构（`models.py`）**：借鉴 NVIDIA PilotNet，采用 5 层卷积（`Conv2d(3->24->36->48->64->64)` + `ELU` + `Dropout(0.5)`）接 4 层全连接（`8320 -> 100 -> 50 -> 10 -> 1`），使用 MSE Loss 回归连续转向角速度。
- **模型压缩与部署链**：
  `PyTorch (.pth)` → `export_onnx.py (opset 11, constant folding)` → `onnx_test.py (onnx.checker)` → `onnx_simplified.py (onnx-simplifier)` → `trtexec --fp16` 生成轻量 FP16 TensorRT 引擎（约 2MB）。
- **零拷贝异步推理（`MotionController`）**：
  - 使用 `cuda.pagelocked_empty(..., mem_flags=DEVICEMAP)` 分配锁页映射内存，直接获取设备指针 `get_device_pointer()`，在 Jetson 统一内存架构上消除主机与设备间的冗余拷贝；
  - 使用 `context.execute_async_v2(..., stream.handle)` + `stream.synchronize()` 执行异步推理。

---

## 4. 多线程规控状态机与实车标定分析

### 4.1 三线程并发解耦
- `CameraCapture`（守护线程）：持续读取摄像头最新帧并加互斥锁覆盖，消除 OpenCV 内部缓冲队列导致的画面陈旧延迟。
- `MotionController.spin()`（主线程，30Hz）：执行优先级状态机仲裁与 TensorRT 推理。
- `AsyncPublisher`（守护线程）：通过 `maxsize=5` 有界队列向 `/cmd_vel` 发布控制指令；队列满时主动丢弃最旧指令（`get_nowait`），确保底盘始终执行最新控制量。

### 4.2 已知局限与后续工程演进方向
基于实车测试观察（见 PR #5 / PR #6 实测记录），当前原型存在以下可进一步工程化的方向：
1. **IPC 通信升级**：将 `yolosign.txt` 文件轮询替换为 C++ DeepStream 插件直发 ROS Topic 或零拷贝 `mmap`/POSIX Shared Memory，彻底消除文件 I/O 竞争与 `safe_clear_sign_file()` 清理时序依赖。
2. **开环动作片段向闭环导航升级**：当前起步、解除限速三段式、红灯滑行缓冲仍依赖基于时间的开环速度段（`duration`），受电池电量与地面摩擦系数影响会产生轻微偏移；后续可融合底盘里程计（`/odom`）与 IMU 航向角，将时间开环替换为**距离/航向闭环控制（PID / Pure Pursuit）**。
3. **左右转脚本配置化重构**：当前 `car_auto_left.py` 与 `car_auto_right.py` 存在结构复用，可通过 YAML 路线配置文件 + 策略模式统一为单一参数化控制节点，降低维护成本。
