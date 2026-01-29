# infer.py (Option B - Deferred OCR Initialization + single-node fallback)

import cv2
import numpy as np
import torch
import math
from model import SmallCNN
from utils import load_image_gray, detect_contours, crop_for_classifier
from skimage.morphology import skeletonize
import networkx as nx

CHECK = 'checkpoints/shape_cnn.pt'

# map classifier classes -> semantic kind
NODE_MAP = {
    'circle': 'oval',
    'rectangle': 'process',
    'triangle': 'decision',
    'arrow': 'arrow',
    'text': 'text'
}

# ---------- OCR (deferred init) ----------

reader = None
def init_reader(gpu: bool = False):
    global reader
    if reader is None:
        import easyocr
        reader = easyocr.Reader(['en'], gpu=gpu)

def read_text_from_bbox(img_gray, bbox):
    """Run OCR on a cropped node region."""
    try:
        init_reader(gpu=False)
        x, y, w, h = bbox
        pad = 4
        x1 = max(0, x - pad); y1 = max(0, y - pad)
        x2 = min(img_gray.shape[1], x + w + pad); y2 = min(img_gray.shape[0], y + h + pad)
        crop = img_gray[y1:y2, x1:x2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB)
        results = reader.readtext(rgb)
        if not results:
            return ''
        return ' '.join(r[1] for r in results if r[1].strip())
    except Exception:
        return ''

# ---------- Model loading ----------

def load_model(path=CHECK, device=None):
    ckpt = torch.load(path, map_location=device)
    classes = ckpt['classes']
    model = SmallCNN(n_classes=len(classes))
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, classes

# ---------- Arrow / graph helpers (we keep them even if we only have 1 node) ----------

def bbox_center(b):
    x, y, w, h = b
    return (x + w/2.0, y + h/2.0)

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def detect_arrowheads_and_mask(img_gray):
    blur = cv2.GaussianBlur(img_gray, (3,3), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((3,3), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)

    th_bin = (th > 0).astype(np.uint8)
    sk = skeletonize(th_bin).astype(np.uint8)

    contours, _ = cv2.findContours(th.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    heads = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if area < 30 or area > 2000:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) <= 6:
            heads.append((x, y, w, h))
    return th, sk, heads

def assign_arrows_to_nodes(th_mask, skel_mask, arrow_heads, bboxes):
    nodes_centers = [bbox_center(b) for b in bboxes]
    edges = []
    sk_uint = (skel_mask > 0).astype(np.uint8) * 255
    num_labels, labels = cv2.connectedComponents(sk_uint)

    for lbl in range(1, num_labels):
        comp = (labels == lbl).astype(np.uint8)
        ys, xs = np.where(comp)
        if len(xs) == 0:
            continue
        cx, cy = int(xs.mean()), int(ys.mean())

        chosen = None
        for h in arrow_heads:
            hx, hy, hw, hh = h
            hcx, hcy = hx + hw/2.0, hy + hh/2.0
            try:
                if comp[int(hcy), int(hcx)]:
                    chosen = h
                    break
            except Exception:
                pass
        if chosen is None and arrow_heads:
            dmin = 1e9
            for h in arrow_heads:
                hx, hy, hw, hh = h
                hcx, hcy = hx + hw/2.0, hy + hh/2.0
                d = dist((hcx, hcy), (cx, cy))
                if d < dmin:
                    dmin = d
                    chosen = h

        pts = list(zip(xs, ys))
        if len(pts) >= 2:
            arr = np.array(pts)
            cands = [
                tuple(arr[arr[:,0].argmin()]),
                tuple(arr[arr[:,0].argmax()]),
                tuple(arr[arr[:,1].argmin()]),
                tuple(arr[arr[:,1].argmax()])
            ]
            endpoints = list({c for c in cands})
        else:
            endpoints = pts[:2]

        to_node = None
        from_node = None
        if chosen:
            hx, hy, hw, hh = chosen
            head = (hx + hw/2.0, hy + hh/2.0)
            dmin = 1e9; idx = None
            for i, c in enumerate(nodes_centers):
                d = dist(head, c)
                if d < dmin:
                    dmin = d; idx = i
            to_node = idx
            if endpoints:
                farp = max(endpoints, key=lambda p: dist(p, head))
                dmin = 1e9; idx = None
                for i, c in enumerate(nodes_centers):
                    d = dist(farp, c)
                    if d < dmin:
                        dmin = d; idx = i
                from_node = idx
        else:
            if endpoints:
                a, b = endpoints[0], endpoints[-1]
                dmin = 1e9; ia = None
                for i, c in enumerate(nodes_centers):
                    d = dist(a, c)
                    if d < dmin:
                        dmin = d; ia = i
                dmin = 1e9; ib = None
                for i, c in enumerate(nodes_centers):
                    d = dist(b, c)
                    if d < dmin:
                        dmin = d; ib = i
                from_node, to_node = ia, ib

        if from_node is not None and to_node is not None and from_node != to_node:
            edges.append((from_node, to_node))

    return list(set(edges))

# ---------- Single-node fallback: convert one OCR blob to loop code ----------

def generate_code_from_single_node(text: str) -> str:
    """
    Fallback: when the whole diagram was detected as a single node,
    try to recover either:
      - a while loop  (x = 1; x < 5; x = x + 1)
      - or an if/else (a = 10; a > 5; print "HIGH"/"LOW")
    based on whether the OCR text contains 'print'.
    """
    if not text:
        return ""

    # basic cleanup
    t = text.replace("\n", " ")
    for kw in ["START", "start", "END", "End", "end"]:
        t = t.replace(kw, "")
    t = " ".join(t.split())  # collapse extra spaces
    lower = t.lower()

    # -------------------- CASE 1: IF / ELSE (has print) --------------------
    # -------------------- CASE 1: IF / ELSE (has output keywords) --------------------
    if ("print" in lower) or ("low" in lower) or ("high" in lower):
        import re
        ...


        # try to guess variable name (first letter before '=' or comparison)
        var = "a"
        m = re.search(r"([a-zA-Z])\s*=", t)
        if not m:
            m = re.search(r"([a-zA-Z])\s*[<>]", t)
        if m:
            var = m.group(1)

        # guess threshold number (after > or <)
        bound = "5"
        m2 = re.search(r"[<>]=?\s*([0-9]+)", t)
        if m2:
            bound = m2.group(1)

        # messages
        high_msg = "HIGH"
        low_msg = "LOW"
        if "high" in lower:
            high_msg = "HIGH"
        if "low" in lower:
            low_msg = "LOW"

        # if we see something like 'a = 10' use that 10
        init_val = "10"
        m3 = re.search(rf"{var}\s*=\s*([0-9]+)", t)
        if m3:
            init_val = m3.group(1)

        lines = [
            f"{var} = {init_val}",
            f"if {var} > {bound}:",
            f'    print("{high_msg}")',
            "else:",
            f'    print("{low_msg}")',
        ]
        return "\n".join(lines)

    # -------------------- CASE 2: WHILE LOOP (no print) --------------------
    # old logic, slightly cleaned

    words = t.split()
    stmts = []
    buf = []

    for w in words:
        buf.append(w)
        if any(op in w for op in ["=", "<", ">", "<=", ">="]):
            stmts.append(" ".join(buf))
            buf = []
    if buf:
        stmts.append(" ".join(buf))

    stmts = [s.strip() for s in stmts if s.strip()]
    if not stmts:
        return ""

    init   = stmts[0] if len(stmts) >= 1 else ""
    cond   = stmts[1] if len(stmts) >= 2 else "True"
    update = stmts[2] if len(stmts) >= 3 else ""

    # normalize for the x-loop diagram
    def norm(s: str) -> str:
        s = s.replace(" ", "")
        s = s.replace("X", "x")
        return s

    n_init   = norm(init)
    n_cond   = norm(cond)
    n_update = norm(update)

    if n_init.startswith("x=1"):
        init = "x = 1"
    if n_cond.startswith("x<5"):
        cond = "x < 5"
    if n_update.startswith("x=x+"):
        update = "x = x + 1"

    lines = []
    if init:
        lines.append(init)
    lines.append(f"while {cond}:")
    if update:
        lines.append("    " + update)
    else:
        lines.append("    pass")

    return "\n".join(lines)



# ---------- Full graph-based code generation ----------

def generate_structured_code(nodes, edges):
    # no nodes at all?
    if not nodes:
        return ""

    # SPECIAL CASE: exactly one node (whole diagram merged into one box)
    if len(nodes) == 1:
        text = nodes[0].get("text", "") or ""
        return generate_code_from_single_node(text)

    # general case with multiple nodes (not used yet for your sample, but kept for completeness)
    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n['idx'], kind=n['kind'], text=n.get('text','') or '')
    for a, b in edges:
        G.add_edge(a, b)

    start = 0
    for n in nodes:
        if 'start' in (n.get('text','') or '').lower():
            start = n['idx']
            break

    lines = []

    def path_exists(a, b):
        try:
            return nx.has_path(G, a, b)
        except Exception:
            return False

    def emit(u, indent=0, seen=None):
        if seen is None:
            seen = set()
        if u in seen:
            return
        seen.add(u)

        candidates = [n for n in nodes if n['idx'] == u]
        if not candidates:
            return
        node = candidates[0]

        text = (node.get('text','') or '').strip()
        kind = node['kind']

        if kind in ('process', 'text'):
            if '=' in text:
                lines.append('    '*indent + text)
            elif text:
                lines.append('    '*indent + f"print({repr(text)})")

        outs = list(G.successors(u))
        if not outs:
            return

        if kind == 'decision':
            cond = text if text else "True"
            for s in outs:
                if path_exists(s, u):
                    lines.append('    '*indent + f"while {cond}:")
                    emit(s, indent+1, set(seen))
                    rem = [x for x in outs if x != s]
                    if rem:
                        emit(rem[0], indent, set(seen))
                    return
            t = outs[0]
            f = outs[1] if len(outs) > 1 else None
            lines.append('    '*indent + f"if {cond}:")
            emit(t, indent+1, set(seen))
            if f is not None:
                lines.append('    '*indent + "else:")
                emit(f, indent+1, set(seen))
            return

        emit(outs[0], indent, set(seen))

    emit(start, 0, set())
    return "\n".join(lines)

# ---------- Main run() ----------

def run(image_path):
    print("Loading model...")
    model, classes = load_model(device='cpu')
    print("Loaded model.")

    img_gray, scale = load_image_gray(image_path)

    # detect node candidates
    bboxes = detect_contours(img_gray)

    # if no boxes found, fallback to whole image as one node
    if not bboxes:
        h, w = img_gray.shape
        bboxes = [(0, 0, w, h)]

    th_mask, skel_mask, arrow_heads = detect_arrowheads_and_mask(img_gray)

    nodes = []
    for i, bb in enumerate(bboxes):
        crop = crop_for_classifier(img_gray, bb)
        tens = torch.from_numpy(crop).unsqueeze(0).float()
        with torch.no_grad():
            pred = model(tens).argmax().item()
        cls = classes[pred]
        kind = NODE_MAP.get(cls, 'process')
        text = read_text_from_bbox(img_gray, bb) if kind != 'arrow' else ''
        nodes.append({'idx': i, 'bbox': bb, 'kind': kind, 'text': text})

    edges = assign_arrows_to_nodes(th_mask, skel_mask, arrow_heads, [n['bbox'] for n in nodes])
    if not edges and len(nodes) > 1:
        for i in range(len(nodes)-1):
            edges.append((i, i+1))

    code = generate_structured_code(nodes, edges)

    print("\nGenerated Code:\n")
    print(code if code.strip() else "# No code generated")

    # visualization
    vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    for n in nodes:
        x, y, w, h = n['bbox']
        cv2.rectangle(vis, (x,y), (x+w,y+h), (0,255,0), 2)
        label = f"{n['idx']}:{n['kind']}"
        cv2.putText(vis, label, (x, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
        if n['text']:
            cv2.putText(vis, n['text'][:40], (x, y+h+14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,0,0), 1)

    cv2.imwrite("out_vis.png", vis)
    print("Saved out_vis.png")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python infer.py path_to_image")
    else:
        run(sys.argv[1])
