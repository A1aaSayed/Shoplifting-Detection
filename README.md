# 🛡️ AI-Powered Shoplifting Detection System
A deep learning-based computer vision application designed to identify shoplifting activities in retail surveillance videos. The system leverages Temporal Feature Extraction and Transfer Learning to provide real-time analysis through a web-based interface.

## Demo
![AI Security Guard](shoplifting_demo.gif)

## 🚀 Key Features
- **Video-Based Inference:** Analyzes sequences of frames to detect suspicious motion patterns rather than static images.
- **Transfer Learning:** Built upon the **MobileNetV2** architecture for high-speed, efficient feature extraction.
- **Web Interface:** A user-friendly **Django** dashboard for uploading videos and viewing detection results with confidence scores.
- **Duplicate Removal:** Includes a preprocessing script to clean datasets by removing identical video files using MD5 hashing.

## 🏗️ Technical Architecture
### 1. Model Structure
The system uses a **TimeDistributed** architecture to process video sequences:
* **Base Model:** MobileNetV2 (Pre-trained on ImageNet, top layers removed).
* **Temporal Layer:** GlobalAveragePooling1D to aggregate features across the time dimension.
* **Dense Layers:** 128 units with ReLU activation and Dropout (0.5) for regularization.
* **Output Layer:** Sigmoid activation for binary classification (Normal vs. Shoplifting).

### 2. Hyperparameters
| Parameter | Value |
| :--- | :--- |
| **Input Resolution** | 128 x 128 pixels |
| **Sequence Length** | 20 Frames per video |
| **Batch Size** | 4 |
| **Optimizer** | Adam (Learning Rate: 1e-4) |
| **Preprocessing** | RGB conversion & MobileNetV2 Scaling ([-1, 1]) |

### 📁 Project Structure
Shoplifting-Detection/
├── detector/               # Django Application
│   ├── ml_models/          # Saved .h5 Model files
│   ├── utils.py            # Video processing & Sampling logic
│   ├── views.py            # Inference & Web logic
│   └── urls.py             # App routing
├── media/                  # Storage for uploaded test videos
├── templates/              # HTML Frontend (Upload & Result pages)
├── manage.py               # Django Project manager
└── requirements.txt        # Project dependencies

## ⚙️ Installation & Setup
### 1. Clone the Repository
``` bash
git clone https://github.com/A1aaSayed/Shoplifting-Detection.git
```
``` bash
cd shoplifting-detection/ShopliftingProject
```

### 2. Install Dependencies
Ensure you have Python 3.10+ installed.
``` bash
pip install -r requirements.txt
```
### 3. Run Database Migrations
``` bash
python manage.py migrate
```
### 4. Start the Server

```bash
python manage.py runserver
```

Access the application at `http://127.0.0.1:8000/`.

## 📊 Preprocessing Logic
The system processes videos using a Uniform Sampling strategy:
1. **Frame Extraction:** Extracts exactly 20 frames per video, regardless of length, using a calculated step size: step = total_frames // 20.
2. **Normalization:** Converts frames to RGB and applies MobileNetV2 scaling: $f(x) = \frac{x}{127.5} - 1$.
3. **Padding:** Videos shorter than 20 frames are zero-padded to maintain consistent input shapes.

## 🛠️ Requirements
* **Django:** Web Framework.
* **TensorFlow/Keras:** Model loading and inference.
* **OpenCV (cv2):** Video frame extraction and resizing.
* **NumPy:** Numerical operations and array manipulation.

## 📝 Future Improvements
* **Unfreezing Layers:** Fine-tuning the base MobileNetV2 layers to improve accuracy on specific retail environments.
* **Real-time Stream:** Adding support for RTSP camera feeds.
* **Higher Resolution:** Moving to 224x224 input size for better detection of small objects.
