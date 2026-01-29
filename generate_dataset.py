# generate_dataset.py
# Generate synthetic images of hand-drawn-ish shapes (circle, rectangle, triangle, arrow, text-box)
import os
import random
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

OUT = 'data'
CLASSES = ['circle','rectangle','triangle','arrow','text']

def random_hand_drawn(draw, kind, bbox):
    x1,y1,x2,y2 = bbox
    w = x2-x1; h = y2-y1
    if kind == 'circle':
        r = min(w,h)//2 - 4
        cx = x1 + w//2 + random.randint(-5,5)
        cy = y1 + h//2 + random.randint(-5,5)
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], outline=0, width=3)
    elif kind == 'rectangle':
        offset = 6
        points = [(x1+offset+random.randint(-4,4), y1+offset+random.randint(-4,4)),
                  (x2-offset+random.randint(-4,4), y1+offset+random.randint(-4,4)),
                  (x2-offset+random.randint(-4,4), y2-offset+random.randint(-4,4)),
                  (x1+offset+random.randint(-4,4), y2-offset+random.randint(-4,4))]
        draw.line(points+[points[0]], fill=0, width=3)
    elif kind == 'triangle':
        p1 = (x1 + w//2 + random.randint(-6,6), y1+random.randint(4,12))
        p2 = (x2-random.randint(6,12), y2-random.randint(6,12))
        p3 = (x1+random.randint(6,12), y2-random.randint(6,12))
        draw.line([p1,p2,p3,p1], fill=0, width=3)
    elif kind == 'arrow':
        xA = x1+random.randint(8,16); yA = y1 + h//2 + random.randint(-6,6)
        xB = x2-random.randint(8,16); yB = yA + random.randint(-6,6)
        draw.line([xA,yA,xB,yB], fill=0, width=3)
        draw.line([xB,yB, xB-10, yB-6], fill=0, width=3)
        draw.line([xB,yB, xB-10, yB+6], fill=0, width=3)
    elif kind == 'text':
        words = ['x','y','sum','i','count','cond']
        txt = random.choice(words)
        fnt = ImageFont.load_default()
        tx = x1 + random.randint(6,12)
        ty = y1 + random.randint(6,12)
        draw.text((tx,ty), txt, font=fnt, fill=0)

def make_image(kind, size=(64,64)):
    img = Image.new('L', size, color=255)
    draw = ImageDraw.Draw(img)
    pad = 6
    bbox = (pad, pad, size[0]-pad, size[1]-pad)
    random_hand_drawn(draw, kind, bbox)
    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.random()*1.2))
    arr = np.array(img)
    if random.random() < 0.5:
        mask = np.random.rand(*arr.shape) < 0.02
        arr[mask] = 0
        img = Image.fromarray(arr)
    return img

def build_dataset(out_dir='data', n_per=200):
    os.makedirs(out_dir, exist_ok=True)
    for cls in CLASSES:
        d = os.path.join(out_dir, cls)
        os.makedirs(d, exist_ok=True)
        for i in range(n_per):
            img = make_image(cls, size=(64,64))
            path = os.path.join(d, f'{cls}_{i:04d}.png')
            img.save(path)
    print('Dataset created at', out_dir)

if __name__ == '__main__':
    build_dataset(OUT, n_per=200)
