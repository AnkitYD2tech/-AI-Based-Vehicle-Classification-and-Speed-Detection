## Project Description

Developed an AI-powered vehicle classification, tracking, and speed detection system using **Python, OpenCV, YOLOv8, and DeepSORT** to monitor vehicle movements and estimate their real-time speeds from traffic surveillance videos.

The system integrates two YOLO-based detection models: a pre-trained YOLOv8 model for detecting cars, motorcycles, buses, and trucks, and a custom-trained YOLO model for detecting autorickshaws. DeepSORT is used to assign unique IDs and track vehicles across video frames, while duplicate detection filtering helps prevent multiple IDs for the same vehicle.

Vehicle speed is calculated using two virtual reference lines placed at a known real-world distance of 40 meters. The system records the time taken by each tracked vehicle to travel between these lines and calculates its speed in km/h using timestamp interpolation for improved measurement accuracy.

An interactive OpenCV dashboard displays vehicle IDs, classifications, estimated speeds, FPS, average speed, maximum speed, and speed-limit violations. Finally, the system automatically generates an Excel report containing vehicle IDs, vehicle types, line-crossing timestamps, calculated speeds, and over-speeding status.

### Key Features
- Real-time vehicle detection and classification.
- Supports Cars, Motorcycles, Buses, Trucks, and Autorickshaws.
- YOLOv8-based object detection with a custom-trained model.
- DeepSORT-based multi-object tracking with unique vehicle IDs.
- Duplicate detection filtering to reduce overlapping detections.
- Vehicle speed estimation using two reference lines and a 40-meter distance.
- Sub-frame timestamp interpolation for improved crossing-time estimation.
- Automatic over-speeding detection using a configurable 30 km/h speed limit.
- Live monitoring dashboard with FPS and vehicle statistics.
- Automatic Excel report generation using OpenPyXL.

### Technologies Used
- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Object Detection:** YOLOv8 (Ultralytics)
- **Object Tracking:** DeepSORT
- **Deep Learning:** PyTorch
- **Numerical Computing:** NumPy
- **Report Generation:** OpenPyXL

### Applications
- Intelligent Traffic Monitoring Systems
- Smart City Traffic Surveillance
- Vehicle Speed Monitoring
- Road Safety and Over-Speeding Detection
- Traffic Data Collection and Analysis

**Project Objective:** To develop an automated traffic surveillance solution that combines computer vision, deep learning, and object tracking to classify vehicles, estimate their speeds, identify speed-limit violations, and generate structured traffic monitoring reports.
