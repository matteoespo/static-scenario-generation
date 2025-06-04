# Static Scenario Generation Pipeline for Automated Driving

This repository contains the codebase for the Master's Interdisciplinary Project (IDP) titled **Static Scenario Generation Pipeline for Automated Driving** conducted at the Technical University of Munich (TUM). The project provides a pipeline to acquire, process, and integrate real-world data into a simulation environment (CARLA) for autonomous driving research.

## Project Structure
- `docs/`: Contains the detailed project report (`Report_IDP.pdf`) which documents the entire methodology and the digital twin creation for the EDGAR research vehicle.
- `src/`: Source code divided by processing stages.
  - `data_processing/`: Scripts to extract and process data from ROS bags/recordings.
  - `building_extraction/`: Code to segment and extract buildings from point cloud data.
  - `object_extraction/`: Clustering and object extraction using perception data.
  - `segmentation/`: Point cloud semantic segmentation networks (e.g., RandLA-Net, Cylinder3D).
  - `meshing_and_photogrammetry/`: Scripts for transforming point clouds into meshes and handling photogrammetry models.
  - `utils/`: Plotting and evaluation scripts.
- `configs/`: Configuration files for the segmentation models.
- `requirements/`: Python requirements files. Note there are specific setups for Torch/CUDA and TensorFlow.

*(Note: Data, weights, and results directories are ignored in version control to keep the repository lightweight.)*

## Overview
The goal of this project is to create a digital twin of the TUM campus test track and generate a realistic static scenario for autonomous driving simulation using:
1. **Real-world Data Acquisition**: Utilizing LiDAR, Cameras, and IMU from the EDGAR research vehicle.
2. **3D Reconstruction**: Using GLIM for LiDAR mapping and Photogrammetry.
3. **Object Extraction & Modeling**: Identifying and placing static objects like buildings, traffic signs, and vehicles using Autoware and CenterPoint.
4. **CARLA Integration**: Placing generated assets into the simulation to bridge the sim-to-real gap.

## Setup
You can install the dependencies by using the provided requirement files in `requirements/`, depending on whether you need the TensorFlow or PyTorch (CUDA) environment.

```bash
pip install -r requirements/requirements-torch-cuda.txt
# OR
pip install -r requirements/requirements-tensorflow.txt
```
