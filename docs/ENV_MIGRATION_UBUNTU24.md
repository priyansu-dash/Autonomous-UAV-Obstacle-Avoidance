# Technical Brief: Migrating `drone_env` to Ubuntu 24.04 LTS

## 1. Executive Summary
The legacy `drone_env` Conda environment relies on the `defaults` channel and is configured for a Linux-64 architecture at `/home/pd-2407/miniconda3/envs/drone_env`[cite: 1]. It was built around `python=3.10.20` and legacy Ubuntu 22.04 LTS (ROS 2 Humble) system libraries[cite: 1]. 

Running this exact configuration on Ubuntu 24.04 LTS with **ROS 2 Jazzy Jalisco**, **Gazebo Harmonic**, and **PX4 SITL** causes C-runtime library collisions, broken ROS 2 Python bindings (`rclpy`), and build toolchain shadowing. To ensure stability, the environment must be upgraded to **Python 3.12**, unpinned from legacy OS build hashes, and stripped of pip-installed build tools that conflict with Ubuntu 24.04 native compilers.

---

## 2. Critical Incompatibilities in Current Configuration

* **Python ABI Mismatch (3.10 vs. 3.12):** The current configuration strictly pins `python=3.10.20`[cite: 1]. Ubuntu 24.04 and ROS 2 Jazzy are compiled natively against **Python 3.12**. Attempting to import ROS 2 Python packages (`rclpy`, `px4_msgs`, or `ros2topic`) inside a Python 3.10 environment will trigger ABI segmentation faults and module import errors.
* **Hardcoded OS & C++ Library Build Hashes:** The environment specifies explicit build hashes for core system libraries, including `libgcc-ng=15.2.0=h166f726_8`, `libstdcxx=15.2.0=h39759b7_8`, and `ld_impl_linux-64=2.44=h9e0c5a2_3`[cite: 1]. When loaded alongside Gazebo Harmonic (`libgz-*`) or PX4 SITL binaries compiled against Ubuntu 24.04's native `glibc` (2.39), these pinned libraries will cause symbol lookup errors and dynamic linker crashes.
* **Shadowing Native Build Toolchains:** The environment installs build utilities via pip, specifically `cmake==3.26.0` and `ninja==1.13.0`[cite: 1]. This shadows the native Ubuntu 24.04 system build tools (`cmake` 3.28+), causing `colcon build` and PX4's `make px4_sitl gz_x500` to fail when compiling custom uORB or Micro-XRCE-DDS message bridges.
* **Missing PX4 & ROS 2 Python Dependencies:** While the existing file includes domain packages like `pyoctomap==1.2.1`, `scipy==1.15.3`, and `distro==1.9.0` via pip[cite: 1], modern PX4 simulation and MAVSDK scripting on Python 3.12 require updated core dependencies (`empy`, `jinja2`, `pyyaml`, `lark`, `psutil`, and `mavsdk`) which are currently absent.

---

## 3. Refactored `environment.yml` Specification
**Instructions for Agent:** Replace the contents of the existing `drone_env.yaml` file with the refactored specification below. This configuration upgrades to **Python 3.12**, switches to `conda-forge` for modern C++ ABI compatibility, removes conflicting pip build tools, and adds required PX4/MAVSDK dependencies.

```yaml
name: drone_env
channels:
  - conda-forge
  - defaults
dependencies:
  # Core Python & Runtime (Matched to Ubuntu 24.04 / ROS 2 Jazzy)
  - python=3.12
  - pip
  - wheel
  - setuptools
  - packaging
  
  # Math & Data Science Stack
  - numpy>=1.26.4
  - scipy>=1.13.0
  - matplotlib
  - pandas
  
  # System & Build Utilities (Safe for Conda)
  - pyyaml
  - jinja2
  - psutil
  - requests
  - future
  - lxml
  
  # Pip-specific packages & Robotics scripts
  - pip:
      - distro==1.9.0
      - pyoctomap>=1.2.1
      - mavsdk>=2.0.0
      - empy>=3.3.4
      - lark>=1.1.9
      - colcon-common-extensions
      - vcstool
      - rosdep