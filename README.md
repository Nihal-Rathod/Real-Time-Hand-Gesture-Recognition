# 🤟 Real-Time Human Activity Recognition

A real-time Machine Learning application that recognizes predefined hand gestures from a webcam using **MediaPipe Holistic landmark extraction** and an **LSTM neural network**.

The project captures a sequence of human pose, face, and hand landmarks from live video, converts the landmarks into numerical feature vectors, and passes a fixed-length sequence to a trained LSTM model. The prediction is then stabilized using confidence and temporal consistency logic before being displayed through an interactive Streamlit interface.

> **Project Type:** Educational / Machine Learning / Computer Vision
> **Application:** Real-time webcam gesture recognition
> **Model:** LSTM Neural Network
> **Supported Gestures:** `hello`, `thanks`, `iloveyou`
> **Python:** 3.11.9

---

# 🚀 Live Demo

**Try the deployed application:**
https://real-time-hand-gesture-recognition.streamlit.app/

---

# 📌 Project Overview

Human gesture recognition is a computer-vision problem where visual movement is converted into meaningful classes.

This project uses **MediaPipe Holistic** to extract landmarks from live webcam frames. Instead of directly training the model on raw images, the application works with numerical landmark coordinates representing the detected body, face, and hands.

A sequence of **30 consecutive frames** is collected and passed to an LSTM model. The LSTM learns temporal patterns across the sequence rather than relying on a single image.

The current model recognizes three predefined gestures:

- `hello`
- `thanks`
- `iloveyou`

The trained model is stored as:

```text
action.keras
```

and is loaded directly by the Streamlit application for real-time inference.

---

# ✨ Features

## 🎥 Real-Time Webcam Recognition

The Streamlit application accesses the user's webcam through `streamlit-webrtc` and processes video frames continuously.

The application:

- Captures live webcam frames
- Extracts MediaPipe Holistic landmarks
- Builds a rolling 30-frame sequence
- Sends the sequence to the trained LSTM model
- Displays the predicted gesture and confidence
- Shows the detected landmarks directly on the video feed

---

## 🧍 MediaPipe Holistic Landmark Extraction

The application uses **MediaPipe Holistic** to detect and process human landmarks from each frame.

The extracted information includes:

- Face landmarks
- Pose landmarks
- Left-hand landmarks
- Right-hand landmarks

These landmarks are converted into a numerical feature vector before being passed into the sequence model.

---

## 🧠 LSTM-Based Temporal Classification

The project uses an **LSTM (Long Short-Term Memory)** neural network.

LSTM is suitable for this task because gestures are temporal patterns. The model receives multiple consecutive frames rather than treating every frame independently.

The inference structure is:

```text
Webcam Frame
     │
     ▼
MediaPipe Holistic
     │
     ▼
Landmark Extraction
     │
     ▼
Feature Vector
     │
     ▼
30-Frame Sequence
     │
     ▼
LSTM Model
     │
     ▼
Gesture Probability
     │
     ▼
Temporal Stabilization
     │
     ▼
Recognized Gesture
```

---

## 📊 Prediction Confidence

The application displays the probability distribution for the supported gestures.

For example:

```text
hello:     95%
thanks:     5%
iloveyou:   0%
```

The current gesture and its confidence are also displayed separately in the dashboard.

---

## 🔄 Temporal Prediction Stabilization

Instead of immediately committing every raw model prediction, the application uses temporal logic to improve stability.

The system considers:

- Prediction confidence
- Stable prediction threshold
- Recent prediction history
- Majority voting
- Cooldown between committed gestures

This helps reduce rapid prediction changes caused by individual noisy frames.

---

## 📝 Gesture Sequence Tracking

Recognized gestures can be committed into a running sequence.

For example:

```text
thanks → hello → iloveyou → hello
```

There is **no predefined gesture sequence that the user must follow**.

Users can perform any supported gesture in any order.

For example, all of the following are valid:

```text
hello → thanks → iloveyou
```

```text
iloveyou → hello → thanks
```

```text
thanks → thanks → hello → iloveyou
```

The application simply records gestures that have been successfully stabilized and committed during the current session.

---

## 📡 Live Processing Information

The interface displays useful runtime information including:

- Sequence window
- Prediction threshold
- Stable/commit threshold
- LSTM architecture
- MediaPipe landmark source
- Number of supported classes
- Current gesture
- Prediction confidence
- Live FPS

---

# 🛠️ Technologies Used

### Programming Language

- Python 3.11.9

The project was developed and verified using **Python 3.11.9**.

### Machine Learning

- TensorFlow
- Keras
- LSTM Neural Network
- Scikit-learn

### Computer Vision

- MediaPipe
- OpenCV

### Application Framework

- Streamlit
- Streamlit-WebRTC

### Numerical / Scientific Computing

- NumPy
- SciPy

### Visualization / Development

- Matplotlib
- Jupyter Notebook

---

# 🤖 Machine Learning Model

## Algorithm

The final model is an:

**LSTM (Long Short-Term Memory) Neural Network**

The model is designed to learn temporal relationships between consecutive landmark frames.

The training workflow is documented in:

```text
gesture_recognition_training.ipynb
```

The trained model is exported as:

```text
action.keras
```

The Streamlit application loads this trained model during startup and uses it for inference without retraining.

---

## Model Input

The model processes a fixed sequence of:

```text
30 frames
```

Each frame is represented by:

```text
1662 features
```

Therefore, a prediction sequence has the structure:

```text
(30, 1662)
```

This allows the LSTM to learn movement patterns across time.

---

## Prediction Target

The model currently predicts three gesture classes:

| Class | Gesture    |
| ----: | ---------- |
|   `0` | `hello`    |
|   `1` | `thanks`   |
|   `2` | `iloveyou` |

The exact class order used by the application is defined in the training and inference workflow.

---

# 🔬 Feature Extraction Pipeline

The project does not train directly on raw webcam images.

Instead, each video frame is processed through MediaPipe Holistic.

The pipeline is:

```text
Raw Webcam Frame
        │
        ▼
MediaPipe Holistic
        │
        ├── Face Landmarks
        ├── Pose Landmarks
        ├── Left Hand Landmarks
        └── Right Hand Landmarks
        │
        ▼
Flattened Landmark Features
        │
        ▼
30 Consecutive Frames
        │
        ▼
LSTM Classifier
        │
        ▼
Gesture Prediction
```

This converts visual movement into a structured numerical representation suitable for sequence-based Machine Learning.

---

# 🧪 Training Workflow

The Machine Learning development workflow is contained in:

```text
gesture_recognition_training.ipynb
```

The notebook is used for:

1. Defining the gesture classes
2. Capturing gesture data
3. Accessing the captured gesture data
4. Preparing landmark sequences
5. Creating training and testing data
6. Encoding gesture labels
7. Building the LSTM model
8. Training the neural network
9. Evaluating the model
10. Saving the trained model

The final trained model is saved as:

```text
action.keras
```

The notebook is retained in the repository so that the model-development process remains documented and the dataset-collection/training workflow can be reproduced.

---

# 📂 Dataset

The project uses a captured landmark dataset stored in:

```text
MP_Data/
```

The dataset contains the captured training sequences for the supported gestures:

```text
hello
thanks
iloveyou
```

The captured data is an important part of the project because it represents the examples used to train the gesture-recognition model.

The dataset consists of landmark sequences rather than raw webcam images.

---

## 🎥 Data Collection

The dataset is **captured as part of this project** rather than being a fixed external dataset.

The data-collection workflow is available in:

```text
gesture_recognition_training.ipynb
```

The training data can therefore be **captured again or extended through the notebook** whenever additional samples are required.

Additional samples can be collected for the existing gestures:

```text
hello
thanks
iloveyou
```

This can be useful for increasing the variety of training examples and improving the model's ability to handle differences in:

- Users
- Hand positions
- Camera angles
- Lighting
- Backgrounds
- Gesture execution

> **Note:** The current `MP_Data/` directory contains the captured dataset used by the trained model. If additional data is collected, the model should be retrained using the updated dataset before the new samples can affect predictions.

---

## ➕ Adding New Gestures

The current model supports:

```text
hello
thanks
iloveyou
```

If additional gesture classes are required, the workflow would involve:

1. Defining the new gesture class
2. Capturing corresponding training sequences
3. Adding the new data to `MP_Data/`
4. Preparing the training and testing data
5. Retraining the LSTM model
6. Exporting the updated model
7. Updating the application configuration

The current Streamlit application uses the already trained:

```text
action.keras
```

model for inference.

> **Important:** Capturing new data or adding new gesture classes requires retraining the model before the new data or gestures can be recognized by the application.

---

# 💾 Model Artifact

The trained model is stored as:

```text
action.keras
```

This file is required by `app.py`.

The application loads the model directly rather than retraining it every time the application starts.

Therefore, the following relationship is important:

```text
gesture_recognition_training.ipynb
     │
     │ training
     ▼
action.keras
     │
     │ inference
     ▼
app.py
```

If `action.keras` is missing, the application cannot perform gesture prediction.

---

# 📁 Project Structure

The current repository structure is:

```text
real-time-hand-gesture-recognition/
│
├── action.keras
├── app.py
├── gesture_recognition_training.ipynb
├── MP_Data/
├── packages.txt
├── README.md
├── requirements.txt
├── screenshots/
│   ├── hello.png
│   ├── thanks.png
│   └── iloveyou.png
```

### File / Directory Description

| File / Directory                     | Purpose                                                                   |
| ------------------------------------ | ------------------------------------------------------------------------- |
| `app.py`                             | Streamlit application for real-time webcam gesture recognition            |
| `gesture_recognition_training.ipynb` | Machine Learning development, data collection, and LSTM training notebook |
| `action.keras`                       | Trained LSTM model used for inference                                     |
| `MP_Data/`                           | Captured gesture training data                                            |
| `packages.txt`                       | Linux system packages required for Streamlit deployment                   |
| `requirements.txt`                   | Pinned Python runtime dependencies                                        |
| `screenshots/`                       | Screenshots demonstrating the working application                         |

The local `.venv/` directory is intentionally excluded from the GitHub repository because it is a machine-specific Python environment.

---

# ⚙️ Installation

## 1. Clone the Repository

```bash
git clone https://github.com/Nihal-Rathod/Real-Time-Hand-Gesture-Recognition.git
cd Real-Time-Hand-Gesture-Recognition
```

---

## 2. Create a Virtual Environment

Python **3.11.9** is recommended for this project.

### Windows

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

The project was verified locally using:

```text
Python 3.11.9
```

---

## 3. Install Dependencies

Install the exact pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

---

# ▶️ Running the Application

Start the Streamlit application with:

```bash
streamlit run app.py
```

After Streamlit starts, open the local URL displayed in the terminal.

Typically:

```text
http://localhost:8501
```

The browser will request permission to access the webcam.

Allow camera access to use the real-time gesture recognition system.

---

# 📋 How to Use

## Step 1 — Launch the Application

Run:

```bash
streamlit run app.py
```

---

## Step 2 — Allow Camera Access

When the application requests camera access, allow the browser to use your webcam.

---

## Step 3 — Position Yourself

Make sure your:

- Face is visible
- Hands are clearly visible when performing hand gestures
- Gesture is inside the camera frame
- Lighting is sufficient

---

## Step 4 — Perform a Gesture

Perform one of the supported gestures:

```text
hello
thanks
iloveyou
```

There is **no required gesture sequence or predefined order**.

You can perform any supported gesture at any time.

For example:

```text
hello → iloveyou → thanks
```

or:

```text
thanks → hello → hello → iloveyou
```

Hold the gesture steadily so that the application can collect enough frames.

---

## Step 5 — Observe the Prediction

The application displays:

- Current gesture
- Prediction confidence
- Probability of each supported gesture
- Detected MediaPipe landmarks
- FPS
- Recognition history

---

## Step 6 — Perform Additional Gestures

After a gesture is stabilized and committed, perform another gesture.

The application can build a recognized sequence such as:

```text
hello → thanks → iloveyou
```

The order is completely determined by the gestures performed by the user.

---

# 📦 Dependencies

The project uses the following pinned dependencies:

```text
numpy==1.26.4
opencv-python-headless==4.11.0.86
mediapipe==0.10.21
tensorflow==2.16.1
matplotlib==3.11.1
scipy==1.13.1
scikit-learn==1.5.2
streamlit==1.60.0
streamlit-webrtc==0.48.2
tornado==6.5.8
av==17.1.0
```

### Dependency Purpose

| Package                  | Purpose                                                   |
| ------------------------ | --------------------------------------------------------- |
| `numpy`                  | Numerical arrays and feature processing                   |
| `opencv-python-headless` | Image and video processing                                |
| `mediapipe`              | Holistic landmark detection                               |
| `tensorflow`             | Neural network training and inference                     |
| `matplotlib`             | Visualization used during development                     |
| `scipy`                  | Scientific computing support                              |
| `scikit-learn`           | Data preparation and Machine Learning utilities           |
| `streamlit`              | Interactive web application                               |
| `streamlit-webrtc`       | Real-time webcam/video streaming                          |
| `tornado`                | Runtime dependency required by the Streamlit-WebRTC setup |
| `av`                     | Audio/video frame handling                                |

---

# 🐧 Deployment System Packages

The Streamlit deployment environment also requires Linux system packages listed in:

```text
packages.txt
```

Current contents:

```text
libgl1
libglib2.0-0t64
```

These packages are system-level Linux dependencies used by the deployment environment and are separate from the Python dependencies in `requirements.txt`.

---

# 📸 Screenshots

The repository includes screenshots demonstrating the real-time application.

### Hello

![Hello gesture](screenshots/hello.png)

### Thanks

![Thanks gesture](screenshots/thanks.png)

### I Love You

![I Love You gesture](screenshots/iloveyou.png)

The screenshots demonstrate:

- Live webcam processing
- MediaPipe landmark visualization
- Gesture prediction
- Prediction confidence
- Real-time application interface

---

# 🔄 End-to-End Workflow

The complete project workflow can be summarized as:

```text
Captured Gesture Data
        │
        ▼
     MP_Data
        │
        ▼
gesture_recognition_training.ipynb
        │
        ├── Data Collection
        ├── Data Preparation
        ├── Landmark Sequences
        ├── Label Preparation
        └── LSTM Training
        │
        ▼
    action.keras
        │
        ▼
       app.py
        │
        ├── Webcam Input
        ├── MediaPipe Holistic
        ├── Landmark Extraction
        ├── 30-Frame Sequence
        ├── LSTM Prediction
        └── Temporal Stabilization
        │
        ▼
   Recognized Gesture
```

---

# 🧪 Reproducibility

The project is designed to run from a standard Python virtual environment.

Python **3.11.9** is recommended for this project.

The environment was verified from a Python `3.11.9` virtual environment using:

```bash
python -m pip install -r requirements.txt
```

The final dependency installation was tested successfully, and:

```bash
python -m pip check
```

returned:

```text
No broken requirements found.
```

The Streamlit application was then launched and tested with all three supported gestures.

The repository does not depend on the developer's local Conda environment.

The trained model is already included in the repository, so users do not need to retrain the model simply to run the application.

The `gesture_recognition_training.ipynb` notebook is included for understanding the Machine Learning workflow, collecting additional gesture data, extending the dataset, and retraining the model.

---

# ⚠️ Known Limitations

## Limited Gesture Classes

The current model recognizes only three predefined gestures:

```text
hello
thanks
iloveyou
```

It cannot automatically recognize gestures outside these classes.

---

## Dataset Scope

The model is trained using the captured data available in `MP_Data/`.

Performance may vary when the application encounters:

- Different users
- Different camera angles
- Different lighting
- Different backgrounds
- Different hand positions
- Gestures performed differently from the training examples

Because the dataset is captured specifically for this project, increasing dataset diversity can help improve generalization.

---

## Real-Time Performance

The application performs MediaPipe landmark extraction and LSTM inference continuously on webcam frames.

Processing speed may vary depending on:

- CPU performance
- Camera resolution
- Lighting
- Background complexity
- System workload

---

## Fixed Input Sequence

The model expects a fixed sequence length of:

```text
30 frames
```

Changing this input structure would require corresponding changes to the model and inference pipeline.

---

## Limited Vocabulary

This project is a gesture-classification system for three custom-trained gestures.

It is **not a complete sign-language translation system** and does not attempt to translate arbitrary continuous sign language.

---

# 🚀 Future Improvements

Potential improvements include:

- Add more gesture classes
- Collect larger and more diverse datasets
- Improve performance across different users
- Add data augmentation
- Improve real-time processing speed
- Add model performance metrics and confusion matrix
- Add precision, recall, and F1-score reporting
- Improve low-light robustness
- Support additional camera configurations
- Add gesture recording directly from the application
- Add a configurable gesture vocabulary
- Improve temporal sequence handling
- Add automated testing
- Explore lightweight models for faster inference
- Extend the system toward continuous gesture or sign-language recognition

---

# 👨‍💻 Author

**Nihal Rathod**

Computer Science Student

GitHub: [Nihal-Rathod](https://github.com/Nihal-Rathod)

LinkedIn: [Nihal Rathod](https://www.linkedin.com/in/nihal-rathod-854650146/)

---

# 📄 License

This project is currently intended for **educational and learning purposes**.

If an open-source license is desired, an MIT License can be added to the repository with a corresponding `LICENSE` file.

---

# ⚠️ Disclaimer

This project is an educational Machine Learning and Computer Vision application.

The predictions generated by the model are statistical classifications based on the gesture patterns represented in the training data.

The system is **not a certified sign-language translation, accessibility, medical, safety, or communication system**.

Prediction performance may vary depending on the user, camera, lighting, environment, gesture execution, and similarity between the input and the training data.

Use this project for **learning, experimentation, demonstration, and portfolio purposes**.
