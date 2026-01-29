# utils.py
import cv2
import numpy as np
from PIL import Image

def load_image_gray(path, max_dim=800):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    h,w = img.shape
    scale = 1.0
    if max(h,w) > max_dim:
        scale = max_dim / max(h,w)
        img = cv2.resize(img, (int(w*scale), int(h*scale)))
    return img, scale

def detect_contours(img_gray):
    # threshold
    blur = cv2.GaussianBlur(img_gray, (5,5), 0)
    _, th = cv2.threshold(blur, 200, 255, cv2.THRESH_BINARY_INV)

    # dilate to separate touching contours
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    th = cv2.dilate(th, kernel, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes=[]
    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)

        # filter out too large bounding boxes (like entire page)
        if w > img_gray.shape[1] * 0.8 or h > img_gray.shape[0] * 0.8:
            continue

        # reject tiny noise
        if w*h < 1000:
            continue

        bboxes.append((x,y,w,h))

    # sort from top to bottom
    bboxes = sorted(bboxes, key=lambda b: (b[1], b[0]))
    return bboxes


def crop_for_classifier(img_gray, bbox, size=(64,64)):
    x,y,w,h = bbox
    pad = 6
    x1 = max(0, x-pad); y1 = max(0, y-pad)
    x2 = min(img_gray.shape[1], x+w+pad); y2 = min(img_gray.shape[0], y+h+pad)
    crop = img_gray[y1:y2, x1:x2]
    pil = Image.fromarray(255-crop)  # invert
    pil = pil.resize(size)
    arr = np.array(pil).astype('float32')/255.0
    arr = (arr - 0.5)/0.5
    return arr[np.newaxis, ...]
