"""Download the pre-trained face, age and gender models (~90 MB) into ./models"""
import os
import urllib.request

BASE = "https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/"
FILES = ["opencv_face_detector.pbtxt", "opencv_face_detector_uint8.pb",
         "age_deploy.prototxt", "age_net.caffemodel",
         "gender_deploy.prototxt", "gender_net.caffemodel"]

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(out, exist_ok=True)
for f in FILES:
    dst = os.path.join(out, f)
    if os.path.exists(dst):
        print("exists  ", f); continue
    print("download", f)
    urllib.request.urlretrieve(BASE + f, dst)
print("Models ready in", out)
