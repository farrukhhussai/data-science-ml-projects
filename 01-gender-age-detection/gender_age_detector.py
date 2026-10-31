"""
Real-time Gender & Age Detection with OpenCV Deep Neural Networks
Author: Farrukh Hussain

Pipeline
    1. Face detection   - SSD ResNet-10 face detector (TensorFlow graph)
    2. Gender CNN       - Levi & Hassner (2015) Caffe model, 2 classes
    3. Age CNN          - same architecture, 8 age groups
Works on images, video files and the webcam.

Usage
    python download_models.py                 # one time, ~90 MB
    python gender_age_detector.py --image people.jpg
    python gender_age_detector.py --video clip.mp4
    python gender_age_detector.py             # webcam (press q to quit)
"""
import argparse
import os
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "models")
MEAN = (78.4263377603, 87.7689143744, 114.895847746)
AGE_BUCKETS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)", "(25-32)", "(38-43)", "(48-53)", "(60-100)"]
GENDERS = ["Male", "Female"]


def load_nets():
    face = cv2.dnn.readNet(os.path.join(M, "opencv_face_detector_uint8.pb"), os.path.join(M, "opencv_face_detector.pbtxt"))
    age = cv2.dnn.readNet(os.path.join(M, "age_net.caffemodel"), os.path.join(M, "age_deploy.prototxt"))
    gender = cv2.dnn.readNet(os.path.join(M, "gender_net.caffemodel"), os.path.join(M, "gender_deploy.prototxt"))
    return face, age, gender


def detect_faces(net, frame, conf_th=0.7):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104, 117, 123], swapRB=True, crop=False)
    net.setInput(blob)
    det = net.forward()
    boxes = []
    for i in range(det.shape[2]):
        conf = float(det[0, 0, i, 2])
        if conf > conf_th:
            x1, y1, x2, y2 = (det[0, 0, i, 3:7] * [w, h, w, h]).astype(int)
            boxes.append((int(max(0, x1)), int(max(0, y1)), int(min(w - 1, x2)), int(min(h - 1, y2)), conf))
    return boxes


def predict(frame, nets, pad=20):
    face_net, age_net, gender_net = nets
    results = []
    for x1, y1, x2, y2, conf in detect_faces(face_net, frame):
        face = frame[max(0, y1 - pad):min(y2 + pad, frame.shape[0] - 1), max(0, x1 - pad):min(x2 + pad, frame.shape[1] - 1)]
        if face.size == 0:
            continue
        blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MEAN, swapRB=False)
        gender_net.setInput(blob); g = gender_net.forward()[0]
        age_net.setInput(blob); a = age_net.forward()[0]
        results.append({"box": (x1, y1, x2, y2), "face_conf": conf,
                        "gender": GENDERS[g.argmax()], "gender_conf": float(g.max()),
                        "age": AGE_BUCKETS[a.argmax()], "age_conf": float(a.max())})
    return results


def draw(frame, results):
    for r in results:
        x1, y1, x2, y2 = r["box"]
        color = (75, 168, 200) if r["gender"] == "Male" else (233, 165, 14)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f'{r["gender"]} {r["gender_conf"]:.0%}, Age {r["age"]}'
        cv2.putText(frame, label, (x1, max(15, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image"); ap.add_argument("--video"); ap.add_argument("--out", default="output.jpg")
    args = ap.parse_args()
    nets = load_nets()
    if args.image:
        img = cv2.imread(args.image)
        res = predict(img, nets)
        for r in res:
            print(f'Face {r["box"]}: {r["gender"]} ({r["gender_conf"]:.2f}), age {r["age"]} ({r["age_conf"]:.2f})')
        cv2.imwrite(args.out, draw(img, res)); print("Saved", args.out)
        return
    cap = cv2.VideoCapture(args.video if args.video else 0)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("Gender & Age Detection - press q to quit", draw(frame, predict(frame, nets)))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
