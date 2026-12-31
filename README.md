<div align="center">

# DexRoam

**Learning Mobile Bimanual Dexterous&nbsp;Manipulation<br>from Egocentric Whole-Body Human&nbsp;Demonstrations**

**CoRL 2026** &nbsp;·&nbsp; [Paper (PDF)](https://dexroam.github.io/assets/paper/DexRoam_Paper.pdf) &nbsp;·&nbsp; [Video](https://youtu.be/-uQx2pn8hkc)

[![Website](https://img.shields.io/badge/Website-DexRoam-1f6feb.svg)](https://dexroam.github.io/) [![arXiv](https://img.shields.io/badge/arXiv-2609.35761-b31b1b.svg)](https://arxiv.org/abs/2609.35761) [![Policy Training Code](https://img.shields.io/badge/Policy%20Training-Code-181717?logo=github&logoColor=white)](https://github.com/zhourui9813/DexRoam-Policy-Training) [![Hardware](https://img.shields.io/badge/Hardware-Google%20Docs-4285F4?logo=googledocs&logoColor=white)](https://docs.google.com/document/d/1fHvN4iPmd4ubBjKe_wXvZgA8-xidLD2B3mQOxtPLVF0/edit?tab=t.0) [![Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/datasets/zhourui9813/DexRoam_Realworld_Data)

<p>
  <a href="https://dexroam.github.io/#capture">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="./assets/media/human_data_collection_dark.png">
      <source media="(prefers-color-scheme: light)" srcset="./assets/media/human_data_collection_light.png">
      <img src="./assets/media/human_data_collection_light.png" width="39%" alt="DexRoam uses a Meta Quest 3 and ZED Mini to record egocentric RGB, head pose, hand keypoints, and 33 body joints">
    </picture>
  </a>&nbsp;
  <a href="https://dexroam.github.io/assets/video/human_data.mp4">
    <img src="./assets/media/dexroam_capture.webp" width="56%" alt="A human demonstration and its synchronized whole-body trajectory">
    <br>Full-resolution capture demo (25 s)
  </a>
</p>

[**Rui&nbsp;Zhou**](https://zhourui9813.github.io/)<sup>1,2,\*</sup>,
[**Yibo&nbsp;Yuan**](https://xiaoxiaoabo.github.io/)<sup>4,2,\*</sup>,
[**Junkai&nbsp;Zhao**](https://openreview.net/profile?id=~Junkai_Zhao1)<sup>2,\*,†</sup>,
[**Fangyuan&nbsp;Zhao**](https://scholar.google.com.hk/citations?hl=zh-CN&user=opKtK9oAAAAJ)<sup>3</sup>,<br>
[**Xiaoguang&nbsp;Zhao**](https://openreview.net/profile?id=~Xiaoguang_Zhao1)<sup>5</sup>,
[**Shanghang&nbsp;Zhang**](https://scholar.google.com/citations?user=voqw10cAAAAJ)<sup>3,✉</sup>,
[**Sirui&nbsp;Han**](https://siruihan2024.github.io/)<sup>1,✉</sup>

<sup>1</sup>The Hong Kong University of Science and Technology &nbsp;
<sup>2</sup>Beijing Academy of Artificial Intelligence<br>
<sup>3</sup>State Key Laboratory of Multimedia Information Processing, School of Computer Science, Peking University<br>
<sup>4</sup>Beihang University &nbsp;
<sup>5</sup>Institute of Automation, Chinese Academy of Sciences

</div>

---

## 🔥 Highlights

- 🥽 **Tracker-free capture** — Record first-person stereo video with a Meta Quest 3 and a ZED Mini, without external cameras or body-worn trackers.
- 👐 **Whole-body tracking** — Synchronize head pose, hand keypoints, and 33 body joint poses with video in a single HDF5 file per demonstration.
- 🤖 **Human-to-robot alignment** — Map whole-body motion to Astribot and finger movements to XHand, then resample the trajectory to the desired length.
- 📈 **Data efficiency** — With human demonstrations, policies approached or matched [the robot-only baseline](https://dexroam.github.io/#data-efficiency) using **50% fewer robot demonstrations** (25 vs. 50).

## 🚀 Quick Start

```bash
git clone https://github.com/zhourui9813/DexRoam.git
cd DexRoam
```

- **Record** your own demonstrations with the [capture setup guide](#-human-motion-capture).
- **Replay or align** a DexRoam human recording. [Inspect the skeleton](#8-visualize-captured-trajectories) or [generate a robot trajectory](#-human-robot-alignment) without collecting robot data.
- **Train** GR00T N1.7 or π₀.₅ in the [policy training repository](https://github.com/zhourui9813/DexRoam-Policy-Training). The [Hugging Face dataset](https://huggingface.co/datasets/zhourui9813/DexRoam_Realworld_Data) contains robot demonstrations for this step.

## 📋 Table of Contents

- [Repository Structure](#-repository-structure)
- [Human Motion Capture](#-human-motion-capture)
  - [Environment Setup](#1-environment-setup)
  - [Install ZED SDK and PyZED](#2-install-zed-sdk-and-pyzed)
  - [Install ADB](#3-install-adb)
  - [Hardware Setup](#4-hardware-setup)
  - [Quest 3 Prerequisites](#5-quest-3-prerequisites)
  - [Run the Capture System](#6-run-the-capture-system)
  - [Collect Demonstrations](#7-collect-demonstrations)
  - [Visualize Captured Trajectories](#8-visualize-captured-trajectories)
- [Human-Robot Alignment](#-human-robot-alignment)
  - [Align a single episode without robot data](#align-a-single-episode-without-robot-data)
  - [Match the average length of robot demonstrations](#match-the-average-length-of-robot-demonstrations)
- [Acknowledgments](#-acknowledgments)
- [Citation](#-citation)

## 📁 Repository Structure

<details>
<summary>View the directory tree</summary>

```text
DexRoam/
├── assets/
│   ├── 3d_model/                             # Quest 3 and ZED Mini mounting model
│   └── media/                                # README images and animations
├── docs/
│   ├── Ego_Wholebody_Mocap_Reference.md      # Architecture, configuration, and troubleshooting
│   └── Human_Robot_Alignment_Reference.md    # Retargeting and resampling
├── ego_wholebody_mocap/                      # Real-time capture and HDF5 recording
│   ├── devices/                              # Quest/WebXR streaming and ZED camera interfaces
│   ├── gestures/                             # Pinch recognition and capture state machine
│   ├── runtime/                              # Runtime orchestration package
│   ├── storage/                              # Episode management, HDF5 schema, and asynchronous writing
│   ├── ui/                                   # In-headset HUD and runtime display state
│   ├── __main__.py                           # `python -m ego_wholebody_mocap` entry point
│   ├── config.py                             # Capture, streaming, and output configuration
│   ├── main.py                               # Main capture-loop orchestration
│   └── paths.py                              # Project and episode output-path helpers
├── human_robot_alignment/
│   ├── dexroam_alignment/                    # Alignment pipeline and CLI
│   ├── configs/                              # XHand retargeting configuration
│   ├── assets/xhand/                         # XHand URDF and meshes
│   ├── third_party/                          # Pinned dex-retargeting source
│   └── README.md                             # Alignment commands and options
├── scripts/
│   └── play_human_skeleton_trajectory.py     # Open3D playback for captured human motion
└── requirements.txt                          # Motion-capture environment
```

</details>

[Capture configuration and troubleshooting](./docs/Ego_Wholebody_Mocap_Reference.md) · [Alignment and resampling options](./docs/Human_Robot_Alignment_Reference.md)

## 🥽 Human Motion Capture

The capture system uses a **Meta Quest 3** for head pose, 33 whole-body joint poses, and hand keypoints, together with a head-mounted **ZED Mini** for synchronized egocentric stereo RGB observations. It requires Ubuntu 20.04/22.04, Python 3.10, ZED SDK 4.x, PyZED, and ADB.

### 1. Environment Setup

Create and activate a Conda environment with Python 3.10, then install the project dependencies from the repository root:

```bash
conda create -n dexroam-egodata python=3.10
conda activate dexroam-egodata
pip install -r requirements.txt
```

### 2. Install ZED SDK and PyZED

#### 2.1 Install ZED SDK

Download a ZED SDK 4.x release that matches the Ubuntu and CUDA versions installed on the capture computer:

- [ZED SDK 4.2 releases](https://www.stereolabs.com/en-jp/developers/release/4.2)
- [ZED SDK installation guide for Linux](https://www.stereolabs.com/docs/development/zed-sdk/linux)

> [!IMPORTANT]
> ZED SDK 5.x and later versions are currently incompatible with this codebase.

For example:

```bash
sudo apt install zstd
chmod +x ZED_SDK_UbuntuXX_cudaYY.Y_vZ.Z.Z.zstd.run
./ZED_SDK_UbuntuXX_cudaYY.Y_vZ.Z.Z.zstd.run
```

Replace the placeholder version fields with the downloaded installer filename.

#### 2.2 Install PyZED

Follow the [PyZED Python API installation guide](https://www.stereolabs.com/docs/development/python/install). With the `dexroam-egodata` environment active, run the installer included with the ZED SDK:

```bash
conda activate dexroam-egodata
cd /usr/local/zed/
python3 get_python_api.py
```

After installation, verify that `pyzed` can be imported from the `dexroam-egodata` environment.

### 3. Install ADB

ADB provides communication and port forwarding between the Quest 3 and the Linux computer. Download [Android SDK Platform Tools](https://developer.android.com/tools/releases/platform-tools) and extract the archive, for example to:

```text
~/Android_SDK_Platform_Tools/
```

Add the `platform-tools` directory to `PATH` and reload the shell configuration:

```bash
echo 'export PATH=$PATH:$HOME/Android_SDK_Platform_Tools/platform-tools/' >> ~/.bashrc
source ~/.bashrc
```

If Platform Tools was extracted elsewhere, replace `$HOME/Android_SDK_Platform_Tools/` with the actual location.

Verify the ADB installation:

```bash
adb version
```

### 4. Hardware Setup

1. Assemble the Quest 3 and ZED Mini using the camera mount. See the [DexRoam Human Data Capture Hardware guide](https://docs.google.com/document/d/1fHvN4iPmd4ubBjKe_wXvZgA8-xidLD2B3mQOxtPLVF0/edit?tab=t.0#heading=h.qu6rzoh5te7b) for assembly details. The 3D-printable connector models are provided in [`assets/3d_model/`](./assets/3d_model/).
2. Connect the Quest Link cable between the Quest 3 and the computer.
3. Connect the ZED Mini USB cable between the camera and the computer.

> [!IMPORTANT]
> Connect both the Quest 3 and ZED Mini to USB 3.0 ports. Any USB hub or extension cable must support USB 3.0 data transfer and provide sufficient bandwidth.

### 5. Quest 3 Prerequisites

#### 5.1 Enable WebXR Experiments Settings

Open the Quest Browser, navigate to `chrome://flags`, search for `webxr`, enable the relevant **WebXR Experiments** flags, and restart the browser if prompted.

#### 5.2 Configure the Movement Boundary

Create a Quest movement boundary that covers the full data-collection area and is large enough to avoid safety warnings during demonstrations.

<div align="center">
  <img src="./assets/media/VR_Edge.webp" alt="Drawing the Quest 3 movement boundary with a controller" width="600">
</div>

#### 5.3 Allow USB Access

After putting on the Quest 3, open the system **Notifications** panel and select **USB connection detected**. The first connection may also require accepting the USB debugging prompt inside the headset.

### 6. Run the Capture System

#### 6.1 Verify the Quest 3 Connection

Run:

```bash
adb devices
```

A successful connection reports the headset with the `device` status:

```text
List of devices attached
1WMHH123456789    device
```

#### 6.2 Enable Port Forwarding

Forward port `8012` from the Quest 3 to the Linux host:

```bash
adb reverse tcp:8012 tcp:8012
```

The WebXR interface uses this port to communicate with the capture program.

#### 6.3 Configure the Output Directory

Set `OUTPUT_DIR` in `ego_wholebody_mocap/config.py`:

```python
# Base directory for capture output.
# Relative paths are resolved from project root.
OUTPUT_DIR = "data/test_data"
```

Each launch creates a timestamped run directory below the configured location, and saved demonstrations are written there as HDF5 files.

#### 6.4 Launch the Capture Program

From the repository root, activate the environment and launch the module:

```bash
conda activate dexroam-egodata
python -m ego_wholebody_mocap
```

The terminal prints the resolved output directory, gesture controls, ZED configuration, and WebXR server information.

> [!TIP]
> If the ZED camera reports an error during startup, unplug and reconnect its USB Type-C cable, then restart the capture program. This resolves most temporary connection failures.

#### 6.5 Open the Streaming Interface

Open the URL printed by the capture program in the Quest Browser. It is typically:

```text
https://vuer.ai?ws=ws://localhost:8012
```

The page displays the live ZED Mini stream. Use the button at the bottom of the page to enter either **Virtual Reality** or **Pass-through** mode. Initial stream latency usually stabilizes after a short period.

### 7. Collect Demonstrations

The capture system supports gesture-based recording control inside the Quest 3, so normal collection does not require interaction with the computer. Hold each pinch for approximately 0.2 s to activate it.

| Gesture | Function | Behavior |
| --- | --- | --- |
| Left index finger + thumb | **Start recording** | Starts recording after a 1 s delay |
| Left middle finger + thumb | **Stop recording** | Stops the active recording immediately |
| Right middle finger + thumb | **Discard demonstration** | Deletes the pending demonstration |
| Right ring finger + thumb | **Save demonstration** | Saves the pending demonstration to disk |

> [!TIP]
> To reduce accidental triggers, clearly pinch the designated finger and thumb while keeping the other fingers away from the thumb.

Use the following workflow for each demonstration:

1. Prepare the operator, task objects, and environment in their initial states.
2. Confirm that both hands are tracked and the ZED stream is stable.
3. Pinch the left index finger and thumb to arm recording; recording begins after approximately 1 s.
4. Perform the task.
5. Pinch the left middle finger and thumb to stop recording.
6. Inspect the demonstration quality. Pinch the right ring finger and thumb to save it, or the right middle finger and thumb to discard it.
7. Reset the scene and repeat for the next demonstration.

> [!NOTE]
> Discard demonstrations containing task failures, dropped objects, abnormal motion, tracking loss, or other invalid behavior.

<div align="center">
  <img src="./assets/media/VR_Video.webp" alt="Quest view showing hand tracking and the recording status changing from Ready to Recording" width="600">
</div>

### 8. Visualize Captured Trajectories

To replay a saved human demonstration in Open3D, complete the [Python environment setup](#1-environment-setup) and run the following commands from the repository root. Playback does not require a connected headset or camera.

```bash
conda activate dexroam-egodata
python scripts/play_human_skeleton_trajectory.py path/to/episode0001.h5 --loop
```

| Key | Action |
| --- | --- |
| `Space` | Play or pause |
| `N` / `Right` | Advance one frame |
| `P` / `Left` | Go back one frame |
| `R` | Restart from the selected first frame |
| `T` | Show or hide the trajectory |
| `Y` | Switch between chest and head trajectory |
| `F` | Cycle through frustum display modes |
| `G` | Show or hide the ground grid |
| `L` | Enable or disable looping |
| `Q` / `Esc` | Quit |

## 🤖 Human-Robot Alignment

The alignment CLI converts a human recording into base, torso, arm, head, and hand trajectories for Astribot and XHand. It preserves the original frame count unless you select a resampling option.

From the repository root, create a separate Python 3.10 environment for the alignment CLI. These commands install the dependencies for the bundled `dex-retargeting` code.

```bash
conda create -n dexroam-alignment python=3.10 pip
conda activate dexroam-alignment
python -m pip install "numpy>=2.2,<2.3" scipy h5py opencv-python==4.13.0.92 tqdm \
  pin==3.4.0 "cmeel-urdfdom<5" cmeel-tinyxml2==10.0.0 \
  nlopt torch pytransform3d==3.15.0 pyyaml lxml anytree
cd human_robot_alignment
```

### Align a single episode without robot data

Replace `path/to/episode0001.h5` with a human recording from the [capture system](#7-collect-demonstrations). This example writes a 120-frame trajectory without camera images.

```bash
python -m dexroam_alignment path/to/episode0001.h5 \
  -o ../output/episode0001_120.hdf5 \
  --target-length 120 --no-write-images
```

The output file contains 120 timestamps in `/time`, along with the corresponding robot poses and hand commands. To include stereo images from a JPEG recording, omit `--no-write-images`.

### Match the average length of robot demonstrations

To align a directory of human episodes, use `--robot-dir` instead of `--target-length`. Choose an output directory outside both input directories.

```bash
python -m dexroam_alignment path/to/human_dir \
  -o path/to/output_dir \
  --recursive \
  --robot-dir path/to/robot_dir
```

DexRoam reads only the episode lengths from `--robot-dir`. The human recordings supply all poses for retargeting. See the [Human-Robot Alignment Reference](./docs/Human_Robot_Alignment_Reference.md) for other resampling options.

## 🙏 Acknowledgments

We thank the authors of [dex-retargeting](https://github.com/dexsuite/dex-retargeting) and [Vuer](https://github.com/vuer-ai/vuer) for their open-source contributions.

## 📄 Citation

If you find DexRoam helpful, please consider giving this repository a ⭐

```bibtex
@article{zhou2026dexroam,
  title={DexRoam: Learning Mobile Bimanual Dexterous Manipulation from Egocentric Whole-Body Human Demonstrations},
  author={Zhou, Rui and Yuan, Yibo and Zhao, Junkai and Zhao, Fangyuan and Zhao, Xiaoguang and Zhang, Shanghang and Han, Sirui},
  journal={arXiv preprint arXiv:2609.35761},
  year={2026}
}
```
