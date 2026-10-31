# Real-time Gender & Age Detection (OpenCV Deep Learning)

**Author:** Farrukh Hussain · Electrical Engineer (10+ yrs) · MEng ECE, University of Windsor

**Tech:** Python · OpenCV DNN · TensorFlow/Keras

## Why it matters

Computer-vision project from my PG Diploma in Data Science with AI (NED University). Detects faces in images, video or webcam and predicts gender and age group.

## Approach

- Face detection with an SSD ResNet-10 detector (OpenCV DNN)
- Gender and age CNNs (Levi & Hassner, 2015) — 2 gender classes and 8 age groups
- Works on images, video files and live webcam
- `train_utkface_cnn.py`: train your own multi-output Keras CNN (age regression + gender) on the UTKFace dataset

## How to run

```bash
pip install -r requirements.txt
python download_models.py                    # one time, ~90 MB
python gender_age_detector.py --image group_photo.jpg
python gender_age_detector.py --video clip.mp4
python gender_age_detector.py                # webcam, press q to quit
```

**Limitations:** the pre-trained models were trained on the Adience dataset and predict age *groups*, not exact age. Accuracy drops with poor lighting, side profiles and under-represented demographics — a known fairness issue worth discussing in any face-analysis project. OpenCV 5 removed the Caffe importer, so use OpenCV 4.x.
