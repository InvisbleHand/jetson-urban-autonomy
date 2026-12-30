# Jetson Urban Autonomy (`jetson-urban-autonomy`)

[![Platform](https://img.shields.io/badge/Platform-NVIDIA%20Jetson%20(aarch64)-76B900?logo=nvidia)](https://developer.nvidia.com/embedded-computing)
[![ROS](https://img.shields.io/badge/ROS-Melodic-22314E?logo=ros)](http://wiki.ros.org/melodic)
[![Inference](https://img.shields.io/badge/Inference-DeepStream%206.0%20%7C%20TensorRT%20FP16-76B900)](https://developer.nvidia.com/tensorrt)
[![Languages](https://img.shields.io/badge/Languages-C%2B%2B%20%7C%20CUDA%20%7C%20Python-3776AB)]()

面向城市道路复合场景的 **NVIDIA Jetson 边缘端自动驾驶系统**。基于 **ROS Melodic** 构建「双摄感知 — 优先级可抢占规控状态机 — 异步底盘执行 — 语音反馈」完整闭环，融合 **DeepStream-YOLOv5 目标检测（C++ 自定义后处理插件）** 与 **TensorRT FP16 端到端视觉巡线（AutoDriveNet）**，支持红绿灯启停抢占、行人避让挂起恢复、限速/解除限速三段式控制、人行横道礼让与弯道自适应减速。

> 本仓库是从实车演示项目 [urban-traffic](https://github.com/InvisbleHand/urban-traffic) 提炼重构的**纯源码工程展示版**：已剥离 `50+ MB` 编译产物（`*.o`/`*.so`/`*.engine`/`*.wts`）、音频/压缩包与厂商冗余 SDK，并通过规范的 **Git Flow（Feature / Fix 分支 + Pull Request）** 完整呈现核心模块架构与实车调参排障演进过程。

---

## 1. 系统整体架构

系统采用**双摄物理分工 + 边缘异构加速 + ROS 话题解耦**架构：
- **前视 RGB 相机（`/dev/video1`）**：输入 NVIDIA DeepStream 6.0 流水线，运行自定义 11 类城市交通标志 YOLOv5 TensorRT 引擎；通过自定义 C++ 解析插件提取高置信度目标类别与 BBox 面积，桥接发布至 `/yolo_sign`。
- **车道线 USB 相机（`/dev/video0`）**：输入独立采集线程与 PyCUDA 零拷贝映射内存，运行 **TensorRT FP16** 端到端巡线网络（`AutoDriveNet`），30Hz 输出转向角速度。
- **规控主节点（`MotionController`）**：订阅 `/yolo_sign`，基于优先级可抢占有限状态机（FSM）融合感知事件与端到端角速度，经异步非阻塞发布线程输出 `/cmd_vel` 驱动底盘串口控制器。

```mermaid
flowchart LR
    subgraph Sensors["双摄与遥操作输入"]
        CAM1["前视 RGB 相机\n(/dev/video1)"]
        CAM0["车道线 USB 相机\n(/dev/video0)"]
        JOY["PS2 手柄\n(eprobot_joy C++)"]
    end

    subgraph Perception["感知子系统 (DeepStream + ROS Bridge)"]
        DS["DeepStream 6.0 + YOLOv5\nTensorRT Engine"]
        CPP["C++ 自定义解析插件\nnvdsparsebbox_Yolo.cpp\n(conf >= 0.8, area = w*h)"]
        PUB["感知桥接滤波节点\nyolo_sign_publisher1.py\n(面积测距 / 分级防抖 / 滞留帧保护)"]
    end

    subgraph PlanningControl["端到端巡线与规控状态机 (30Hz)"]
        CAP["CameraCapture 独立采图线程"]
        TRT["AutoDriveNet TensorRT FP16\n(PyCUDA DEVICEMAP + async stream)"]
        FSM["Priority-Preemptive FSM\ncar_auto_left / car_auto_right\n(中断挂起恢复 / 弯道自适应降速)"]
        APUB["AsyncPublisher 异步发布线程\n(满队列丢旧帧保实时性)"]
    end

    subgraph Actuation["底盘执行与多模态交互"]
        BASE["ROS 底盘串口驱动\n/cmd_vel (Twist)"]
        AUDIO["链式异步语音播报\nyolo_sign_audio_player.py"]
    end

    CAM1 --> DS --> CPP --> PUB
    PUB -->|"/yolo_sign (YoloSign)"| FSM
    PUB -->|"/yolo_sign"| AUDIO
    CAM0 --> CAP --> TRT --> FSM
    FSM --> APUB -->|"/cmd_vel"| BASE
    JOY -.->|"平方曲线平滑数据采集"| BASE
```

---

## 2. 优先级可抢占有限状态机（FSM）

城市道路中存在多标志重叠触发问题（如**限速区内提前看到远处红灯**、**执行固定轨迹时突发遮挡行人**、**红灯滑行缓冲期手动切换绿灯**）。规控节点设计了分层仲裁与断点恢复状态机：

```mermaid
stateDiagram-v2
    [*] --> InitTrajectory : 上电起步序列 (init_motions)
    InitTrajectory --> NormalCruise : 起步完成

    state NormalCruise {
        [*] --> StraightFast : "|ang_z| <= 0.4 (v = 0.35 m/s)"
        StraightFast --> CornerSlow : "|ang_z| > 0.4"
        CornerSlow --> StraightFast : "|ang_z| <= 0.4 (弯道降速至 0.16 m/s)"
    }

    NormalCruise --> CrosswalkStop : crossing_walk (stop1)
    CrosswalkStop --> NormalCruise : 礼让结束

    NormalCruise --> SpeedLimitSlow : limit (speed_limit_active = True)
    SpeedLimitSlow --> SpeedLimitSlow : 检测到 red -> 置 pending_red 延迟仲裁
    SpeedLimitSlow --> RemoveLimit3Stage : remove_limit (三段式恢复动作)
    RemoveLimit3Stage --> NormalCruise : 动作完成

    NormalCruise --> RedGlideAndLock : red (非限速期)
    RedGlideAndLock --> RedDeadWait : 2.1s 滑行对齐停止线结束 -> 刹停锁定
    RedGlideAndLock --> GreenPreempt : 最高优先级 green 抢占解锁
    RedDeadWait --> GreenPreempt : 最高优先级 green 抢占解锁
    GreenPreempt --> NormalCruise : green_turn 完成

    NormalCruise --> PersonInterrupt : person 紧急制动
    SpeedLimitSlow --> PersonInterrupt : 保存 interrupted_action 与剩余时长
    RemoveLimit3Stage --> PersonInterrupt : 保存 interrupted_action 与剩余时长
    PersonInterrupt --> NormalCruise : 保持 2.0s 后恢复被中断状态或巡线
```

---

## 3. 核心贡献与模块归属说明

本项目基于 **TLS-EPACAR（NVIDIA Jetson + ROS Melodic）** 硬件平台与开源生态构建，个人核心负责工作与集成底座划分如下：

| 模块 | 目录 / 核心文件 | 归属说明 | 核心技术亮点 |
| :--- | :--- | :--- | :--- |
| **多线程规控状态机与实车标定** | `ros_ws/src/e2e/scripts/car_auto_left.py`<br>`ros_ws/src/e2e/scripts/car_auto_right.py` | **核心自研与深度调优** | 三线程非阻塞架构（采图 / 30Hz 推理决策 / 丢旧帧异步发布）；优先级可抢占 FSM 与 `interrupted_action` 断点恢复；弯道自适应降速；左右对称路线实车标定（人行横道防压线、红灯 2.1s 滑行对齐、三段式解除限速） |
| **DeepStream-YOLOv5 训练与 C++ 后处理插件** | `perception/deepstream_yolo/nvdsinfer_custom_impl_Yolo/nvdsparsebbox_Yolo.cpp`<br>`perception/deepstream_yolo/config_infer_primary_yoloV5.txt` | **核心训练与插件定制** | 11 类城市交通标志数据集构建与 YOLOv5s 训练；针对左右转标志关闭 `fliplr=0` 避免方向语义反转；定制 DeepStream C++ 解析函数过滤 `conf >= 0.8` 并输出目标框面积 `w×h` 作为单目距离代理 |
| **E2E 巡线训练与 TensorRT FP16 部署管线** | `ros_ws/src/e2e/scripts/datasetsTool/`<br>`ros_ws/src/e2e/scripts/modelTool/`<br>`ros_ws/src/eprobot_joy/src/eprobot_joy.cpp` | **基于平台管线集成与数据工程实践** | PilotNet 风格 `AutoDriveNet`（5 Conv + ELU + 4 FC）；HSV 空间 V 通道 5 倍亮度增强；`PyTorch -> ONNX -> onnx-simplifier -> trtexec --fp16`；C++ 手柄平方平滑映射（`ratio * |ratio|`）缓解模仿学习角速度双峰分布 |
| **ROS 感知桥接与语音反馈节点** | `ros_ws/src/e2e/scripts/yolo_sign_publisher1.py`<br>`ros_ws/src/e2e/scripts/yolo_sign_audio_player.py` | **基于平台节点集成与参数联调** | 基于 BBox 面积的 11 类标志触发距离阈值；分级防抖发布频率（红绿灯 0.1s / 行人 0.5s / 常规标志 5.0s）；行人静态帧滞留保护（`is_person_stale`）；状态门控与链式语音播报 |

---

## 4. 关键工程排坑与解决思路

1. **方向类交通标志识别左右颠倒（YOLOv5 数据增强陷阱）**
   - **现象**：部署后 `left` 与 `right` 标志频繁误判。
   - **根因**：YOLOv5 默认开启 `fliplr: 0.5` 水平镜像翻转，直接破坏了左右转箭头的语义标签。
   - **解决**：训练超参中强制设置 `fliplr: 0.0` 并重训（约 160 epochs），消除方向误判。
2. **多目标冲突与限速区提前误触发红灯**
   - **现象**：车辆尚在限速区行驶时，前视相机已捕获远处红灯并提前刹停。
   - **解决**：在 C++ 插件输出 `w×h` 面积，在桥接层按类别设定面积阈值（如红灯 `area > 3000`）；同时在状态机中引入 `speed_limit_active` 与 `pending_red` 状态仲裁，限速期内挂起红灯直到 `remove_limit` 动作完成，且允许 `green` 在任意红灯阶段最高优先级瞬时解锁。
3. **人行横道压线与红灯停车位置偏差**
   - **现象**：实车在左/右转路线经过人行横道及红灯停止线时存在惯性过冲或偏航压线。
   - **解决**：独立分支对左右对称路线进行动力学标定（见 [PR #5](../../pull/5) 与 [PR #6](../../pull/6)），将红灯滑行缓冲从 `1.6s` 标定为三段 `2.1s` 贴线缓冲，调整 `remove_limit` 三段式角速度与右转 `angular_scale`（`1.5 -> 1.6`），并对大曲率弯道增加 `|ang_z| > 0.4` 自动减速保护。
4. **边缘端推理延迟与控制抖动**
   - **解决**：端到端网络经 `onnx-simplifier` 化简并由 `trtexec --fp16` 编译为半精度 TensorRT 引擎；推理侧采用 PyCUDA 锁页零拷贝映射内存（`DEVICEMAP`）+ CUDA 异步流（`execute_async_v2`），配合独立采图线程与满队列丢旧帧的 `AsyncPublisher` 维持稳定 30Hz 控制节拍。

---

## 5. Git Flow 分支与 PR 演进记录

本仓库严格按模块化开发与实车排障迭代顺序保留了所有特性分支与 Pull Request 合并历史，便于逐模块审阅 diff：

| PR | 分支名 | 类型 | 核心内容 |
| :---: | :--- | :---: | :--- |
| [#1](../../pull/1) | `feat/deepstream-yolov5-perception` | `feat` | 集成 DeepStream 6.0 YOLOv5 CUDA/C++ 插件，定制 `nvdsparsebbox_Yolo.cpp` 高置信度解析与面积输出 |
| [#2](../../pull/2) | `feat/e2e-tensorrt-pipeline` | `feat` | 集成 C++ 平方平滑手柄采集节点（`eprobot_joy`）、HSV 5x 亮度增强与 PyTorch→ONNX→TensorRT FP16 部署管线 |
| [#3](../../pull/3) | `feat/perception-bridge-and-audio` | `feat` | 集成 `/yolo_sign` 面积测距与分级防抖桥接节点，以及状态门控链式语音播报节点 |
| [#4](../../pull/4) | `feat/fsm-motion-controller` | `feat` | 实现三线程 TensorRT FP16 巡线与优先级可抢占 FSM 规控基线（`car_auto_left/right.py`） |
| [#5](../../pull/5) | `fix/left-route-crosswalk-and-red-buffer` | `fix` | 还原实车左转路线标定：修复人行横道压线、标定 2.1s 红灯滑行缓冲与三段式解除限速参数 |
| [#6](../../pull/6) | `fix/right-route-trajectory-and-preemption` | `fix` | 还原实车右转路线标定：对称镜像起步轨迹、`angular_scale` 增益校准与红灯缓冲对齐 |
| [#7](../../pull/7) | `docs/architecture-and-interview-showcase` | `docs` | 补充 Mermaid 系统架构图、FSM 状态转移图、排坑总结与 [架构深度文档](docs/architecture.md) |

---

## 6. 目录结构

```text
jetson-urban-autonomy/
├── docs/
│   └── architecture.md                      # 系统架构、部署管线与实车局限性/优化演进方案
├── perception/
│   └── deepstream_yolo/                     # DeepStream 6.0 + YOLOv5 C++/CUDA 自定义推理插件
│       ├── config_infer_primary_yoloV5.txt  # Primary GIE 推理与 NMS 配置（11 类）
│       ├── deepstream_app_config.txt        # V4L2 相机流与 OSD 管线配置
│       ├── labels.txt                       # 11 类城市交通标志 ID 映射
│       ├── yolov5_police.cfg                # YOLOv5s 自定义网络结构配置
│       └── nvdsinfer_custom_impl_Yolo/      # C++/CUDA 源码、Makefile 与自定义 bbox 解析器
└── ros_ws/src/
    ├── e2e/                                 # ROS Melodic 端到端巡线与规控功能包
    │   ├── CMakeLists.txt & package.xml
    │   ├── msg/YoloSign.msg                 # 自定义感知消息 (sign_type, area, stamp)
    │   ├── launch/car_auto.launch
    │   └── scripts/
    │       ├── car_auto_left.py             # 左转路线：多线程 TensorRT + 优先级 FSM 主控
    │       ├── car_auto_right.py            # 右转路线：多线程 TensorRT + 优先级 FSM 主控
    │       ├── yolo_sign_publisher1.py      # 感知桥接：面积阈值 + 分级防抖 + 行人滞留帧过滤
    │       ├── yolo_sign_audio_player.py    # 语音反馈：状态门控 + 异步链式播报
    │       ├── datasetsTool/                # 手柄/编程双模式数据采集 + HSV 亮度增强
    │       └── modelTool/                   # AutoDriveNet 训练、ONNX 导出化简与 TensorRT 基准测试
    └── eprobot_joy/                         # C++ PS2 手柄控制节点（平方曲线角速度平滑）
```

---

## 7. Jetson 端快速构建与运行

> 完整硬件配置、模型转换与实车调试细节请参阅 [docs/architecture.md](docs/architecture.md)。

### 7.1 编译 DeepStream-YOLOv5 C++ 插件
```bash
cd perception/deepstream_yolo
CUDA_VER=10.2 make -C nvdsinfer_custom_impl_Yolo
# 将训练导出的 yolov5_police.wts 放置到当前目录后启动（首次自动编译 TensorRT Engine）
deepstream-app -c deepstream_app_config.txt
```

### 7.2 导出 E2E TensorRT FP16 引擎
```bash
cd ros_ws/src/e2e/scripts/modelTool
python export_onnx.py && python onnx_test.py && python onnx_simplified.py

# 在 Jetson 端构建 FP16 TensorRT 引擎
/usr/src/tensorrt/bin/trtexec \
  --onnx=e2e_simplified.onnx \
  --saveEngine=e2e_simplified_fp16.engine \
  --fp16
```

### 7.3 编译并启动 ROS 闭环系统
```bash
cd ros_ws && catkin_make && source devel/setup.bash

# 1) 启动底盘串口驱动（TLS-EPACAR）
roslaunch eprobot_start AIcar_joy.launch

# 2) 启动感知结果 ROS 桥接与语音播报
python ros_ws/src/e2e/scripts/yolo_sign_publisher1.py
python ros_ws/src/e2e/scripts/yolo_sign_audio_player.py

# 3) 按路线启动端到端规控主节点（左转 / 右转）
python ros_ws/src/e2e/scripts/car_auto_left.py   # 或 car_auto_right.py
```
