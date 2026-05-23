# 3D Face Pose Studio

Predict face angles (Yaw, Pitch, Roll) from images and visualize landmarks and head pose axes.

---

## 1️⃣ Project Overview
This project uses a combination of **Mediapipe** and **SVR / MultiOutputRegressor** to estimate facial pose angles from images. It draws both the face landmarks and the 3D axes on the nose.

This project estimates head pose (Yaw, Pitch, Roll) from facial images using:

- **Mediapipe** → for landmark extraction and visualization.  
- **SVR / MultiOutputRegressor** → for regression-based angle prediction.  

It visualizes the 468 facial landmarks and overlays 3D axes on the nose to show orientation.

---

## 2️⃣ What the Notebook Does ?!
- Load face images and their corresponding pose parameters from **.mat** files (e.g., AFLW2000-3D dataset).
- Extract facial landmarks using **MediaPipe FaceMesh**.
- Preprocess landmarks into feature vectors.
- Build a DataFrame linking image IDs, features, and target angles.
- Split data into training/testing sets.
- Train and evaluate a multi-output regression model **(SVR)**.
- Save the trained model for reuse.
- Visualize landmarks and draw 3D axes (head pose) on faces.
- Run live demo via webcam or video, overlaying pose axes in real time.

---

## 3️⃣ Requirements (Libraries Used)
- Python 3.8+ (recommended)
- numpy
- pandas
- scipy
- matplotlib
- seaborn
- scikit-learn
- opencv-python (cv2)
- mediapipe (FaceMesh)
- h5py / scipy.io (for reading .mat files)
- pickle (for saving/loading models)
- (Optional in Google Colab): from google.colab import files, cv2_imshow

In the notebook, mediapipe was sometimes pinned to a specific version (e.g., mediapipe==0.10.18) to avoid compatibility issues.
---

## 4️⃣ Dataset Structure
Expected directory layout (example using AFLW2000-3D):

aflw2000-3d/
  AFLW2000/
    image00001.jpg
    image00001.mat
    image00002.jpg
    image00002.mat
    ...
    
- Each .mat file contains a variable Pose_Para that stores Pitch, Yaw, Roll.
---

## 5️⃣ Code Walkthrough
### Data Loading and Preprocessing

The code starts by loading the compressed dataset (archive.zip), extracting it, and then iterating through the image files and their corresponding .mat files. The preprocess function is crucial here, as it normalizes the raw landmark coordinates from Mediapipe by centering them around the nose and scaling them. This step ensures that the model is not sensitive to the face's size or position in the image.

### Model Training
The preprocessed landmarks become the input features (X), while the Yaw, Pitch, and Roll angles from the .mat files are the target variables (y). A MultiOutputRegressor wrapper with an SVR model is used to train a single model that can predict all three angles simultaneously. The model's performance is then evaluated using metrics like Mean Squared Error (MSE) and R-squared (R²). The trained model is saved using pickle for later use, demonstrating a complete machine learning pipeline.

### Visualization & Prediction
- predict_image_angles: Takes a single image path, detects the face, preprocesses the landmarks, and uses the trained model to predict the pose angles.

- draw_landmarks: Detects a face in an image and draws the 468 landmarks as small green dots, allowing for a visual check of the detection accuracy.

- draw_axis: A utility function that mathematically calculates and draws the 3D XYZ axes based on the predicted Yaw, Pitch, and Roll angles. The axes are color-coded: X-axis (red) for left/right rotation, Y-axis (green) for up/down rotation, and Z-axis (blue) for tilt.

- predict_and_draw: Combines the above functions to perform prediction on an image and overlay both the landmarks and the pose axes on the face.

- predict_and_draw_video: Extends the same logic to video files or a live webcam feed, processing each frame in real-time to continuously predict and visualize the head pose.

---

## 6️⃣ Results
This section displays the performance of the model. by showing the Mean Squared Error (MSE) and R-squared (R²) values for each of the Yaw, Pitch, and Roll angles, as well as the overall results.

### Example Results:

Yaw: MSE: 0.0098, R²: 0.9567
Pitch: MSE: 0.0084, R²: 0.9652
Roll: MSE: 0.0075, R²: 0.9711
Overall: MSE: 0.0086, R²: 0.9643

---
## 7️⃣ How to Use
1. Clone the Repository: Download the project files.

2. Install Libraries: Install the required libraries from the Requirements section. It's recommended to create a virtual environment first.

3. Download Dataset: Download a dataset like AFLW2000-3D and place it in the specified directory structure.

4. Run the Notebook: Execute the code cells in the notebook sequentially.

5. Test Your Own Images/Videos: Use the predict_and_draw or predict_and_draw_video functions with your own image or video paths to test the model in action!
---

## 8️⃣ Challenges and Future Improvements

- Model Robustness: Improve performance in challenging conditions like low light or with partially occluded faces.
- Deep Learning: Explore using deep learning models like Convolutional Neural Networks (CNNs) for higher accuracy.
- User Interface: Develop a Graphical User Interface (GUI) for easier interaction.
- Multi-face Detection: Extend the model to detect and analyze multiple faces in a single image or video.
