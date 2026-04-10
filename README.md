# Real-Time-Anomaly-Segmentation [[Course Project](https://docs.google.com/document/d/1ElljsAprT2qX8RpePSQ3E00y_3oXrtN_CKYC6wqxyFQ/edit?usp=sharing)]
This repository provides a starter-code setup for the Real-Time Anomaly Segmentation project of the Machine Learning Course. It consists of the code base for training ERFNet on the Cityscapes dataset and perform anomaly segmentation.

## Packages
For instructions, please refer to the README in each folder:

* [train](train) contains tools for training the network for semantic segmentation.
* [eval](eval) contains tools for evaluating/visualizing the network's output and performing anomaly segmentation.
* [imagenet](imagenet) Contains script and model for pretraining ERFNet's encoder in Imagenet.
* [trained_models](trained_models) Contains the trained models used in the papers. 


## Anomaly Inference:
# Real-Time Anomaly Segmentation for Road Scenes

This repository contains the implementation of real-time anomaly segmentation models for autonomous driving, developed as part of the Machine Learning course at Politecnico di Torino. The project focuses on detecting **Out-of-Distribution (OoD)** or unknown objects in road scenes using lightweight neural architectures.

## Project Overview
The primary goal is to build and optimize "tiny" anomaly segmentation models that can be deployed on edge devices with strict memory constraints. We explore various strategies, from uncertainty-based metrics to specialized "void" classification and model compression techniques.

### Key Contributions:
* **Architectural Evaluation:** Comparative study of **ENet**, **ERF-Net**, and **BiSeNet** for semantic and anomaly segmentation.
* **Void Classifier:** Training models to treat the "void" (background) class in the Cityscapes dataset as a proxy for anomalies.
* **Temperature Scaling:** Post-processing calibration of Softmax scores to enhance anomaly detection capabilities.
* **Model Optimization:** * **Knowledge Distillation:** Training a reduced version of ENet by transferring knowledge from a larger teacher model to maintain performance with fewer parameters.
    * **Pruning & Quantization:** Reducing model size and latency for edge deployment through weight removal and Int8 quantization.

## Experimental Results

### Void Classifier Performance
Results obtained by training models to recognize the "Void" class as an anomaly:

| Network | mIoU (Cityscapes) | AuPRC (FS Static) | AuPRC (FS L&F) | AuPRC (Road Anomaly) |
| :--- | :---: | :---: | :---: | :---: |
| **ENet** | 54.4% | 10.4% | 10.2% | 14.7% |
| **ERF-Net** | 70.4% | 35.8% | 32.7% | 25.1% |
| **BiSeNet** | 71.3% | 40.1% | 34.6% | 32.7% |

### Temperature Scaling (ERF-Net MSP)
Effect of the temperature parameter $t$ on anomaly detection performance:

| Method | AuPRC (FS Static) | AuPRC (FS L&F) | AuPRC (Road Anomaly) |
| :--- | :---: | :---: | :---: |
| MSP ($t=0.5$) | 11.4% | 11.2% | 12.1% |
| MSP ($t=1.1$) | 16.7% | 12.7% | 17.5% |
| **MSP (Best $t$)** | **16.7%** | **12.7%** | **17.5%** |

## Methodology
1. **Training:** Models were trained on the **Cityscapes** dataset.
2. **Inference:** Anomaly scores were computed using Maximum Softmax Probability (MSP), MaxLogit, and Entropy.
3. **Benchmarks:** Evaluation performed on **Road Anomaly**, **Road Obstacle**, and **Fishyscapes** (FS) datasets.
4. **Optimization:** Applied **Knowledge Distillation** to ENet and performed **Quantization** to reduce the memory footprint from ~1.4MB to ~0.4MB.

## Usage

### Requirements
* Python 3.x
* PyTorch
* torchvision
* NumPy, Matplotlib

### Run Inference
To evaluate the anomaly segmentation performance:
```bash
python evalAnomaly.py --input [path_to_dataset] --loadDir [path_to_model] --model [enet/erfnet/bisenet] --method [msp/maxlogit/entropy]
```
##Authors

- Giuseppe Monteasi

- Alessandro Manera 

- Emanuele Sanna 
 

---
Machine Learning Course Project - Politecnico di Torino