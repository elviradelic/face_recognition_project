# Face Recognition Project

This project focuses on detecting and recognizing faces of actors from a video file.  
The main goal is to process video input, detect faces in each frame, and compare them with a predefined dataset of known individuals.

The system is based on computer vision techniques and uses a pre-trained deep learning model for face detection and recognition. Detected faces are matched against a collection of reference images, and the program attempts to identify the person based on similarity scores.

The video is processed frame by frame using OpenCV, while face recognition is handled through the InsightFace library. This combination allows efficient detection and relatively accurate matching of faces in real-time or pre-recorded video.

## Technologies Used

- Python  
- OpenCV (for video processing and frame handling)  
- InsightFace (for face detection and recognition)  
- NumPy (for numerical operations)

## How to Run

1. Install dependencies:

pip install -r requirements.txt

2. Run the application:

python -m app.main

Before running, make sure:
- the `known_faces` folder contains images of people you want to recognize
- the `samples` folder contains a video file for testing

## Notes

- The project uses a local dataset of images for recognition.
- Recognition accuracy depends on image quality and lighting conditions.
- The `.env` file is excluded for security reasons.
- The virtual environment (`.venv`) is not included in the repository.

## Author

Elvira Delic