"""Cắt ảnh dòng (textline) của M5HisDoc theo tọa độ nhãn.

Cấu trúc đầu vào (mỗi tập: M5HisDoc_hard / M5HisDoc_regular):
  <root>/images/image_N.jpg
  <root>/label_textline/image_N.txt   (mỗi dòng: x1,y1,...,xn,yn,văn bản)

Đầu ra:
  <out>/<tập>/images/<mã trang>_<mã dòng>.png
  <out>/<tập>/labels.jsonl   {"set","page_id","line_id","image","text"}
"""
import argparse, json, os, re
import cv2
import numpy as np

NUM = re.compile(r'-?\d+(?:\.\d+)?$')

def parse_line(ln):
    parts = ln.rstrip('\n').split(',')
    k = 0
    while k < len(parts) and NUM.match(parts[k].strip()):
        k += 1
    if k < 8 or k % 2:                       # cần >= 4 điểm, số tọa độ chẵn
        return None
    pts = np.array(parts[:k], dtype=np.float32).reshape(-1, 2)
    text = ','.join(parts[k:])               # văn bản có thể chứa dấu phẩy
    return pts, text

def crop_quad(img, pts):
    """4 điểm: nắn phối cảnh về hình chữ nhật (thứ tự TL, TR, BR, BL)."""
    w = int(round(max(np.linalg.norm(pts[0]-pts[1]), np.linalg.norm(pts[2]-pts[3]))))
    h = int(round(max(np.linalg.norm(pts[0]-pts[3]), np.linalg.norm(pts[1]-pts[2]))))
    if w < 1 or h < 1:
        return None
    dst = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE,
                               flags=cv2.INTER_CUBIC)

def crop_poly(img, pts):
    """Đa giác (chữ cong): lấy hình chữ nhật bao, phần ngoài đa giác tô trắng."""
    H, W = img.shape[:2]
    x0, y0 = np.floor(pts.min(0)).astype(int); x1, y1 = np.ceil(pts.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    out = img.copy(); out[mask == 0] = 255
    return out[y0:y1, x0:x1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='thư mục tập, ví dụ .../M5HisDoc_hard')
    ap.add_argument('--name', required=True, help='tên tập để ghi vào nhãn: H hoặc R')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', help='tệp liệt kê mã trang cần cắt (mỗi dòng một mã, vd image_1)')
    ap.add_argument('--rotate', action='store_true', help='xoay dòng dọc thành ngang')
    a = ap.parse_args()

    img_dir = os.path.join(a.root, 'images'); lab_dir = os.path.join(a.root, 'label_textline')
    out_img = os.path.join(a.out, a.name, 'images'); os.makedirs(out_img, exist_ok=True)
    want = set(open(a.ids, encoding='utf-8').read().split()) if a.ids else None
    n_ok = n_skip = n_noimg = 0
    with open(os.path.join(a.out, a.name, 'labels.jsonl'), 'w', encoding='utf-8') as fo:
        for f in sorted(os.listdir(lab_dir)):
            pid = os.path.splitext(f)[0]
            if want is not None and pid not in want:
                continue
            ip = next((os.path.join(img_dir, pid + e) for e in ('.jpg', '.jpeg', '.png')
                       if os.path.exists(os.path.join(img_dir, pid + e))), None)
            if ip is None:
                n_noimg += 1; continue
            img = cv2.imdecode(np.fromfile(ip, np.uint8), cv2.IMREAD_COLOR)
            for i, ln in enumerate(open(os.path.join(lab_dir, f), encoding='utf-8').read().splitlines()):
                if not ln.strip():
                    continue
                r = parse_line(ln)
                if r is None:
                    n_skip += 1; continue
                pts, text = r
                c = crop_quad(img, pts) if len(pts) == 4 else crop_poly(img, pts)
                if c is None or c.size == 0:
                    n_skip += 1; continue
                if a.rotate and c.shape[0] > c.shape[1]:
                    c = cv2.rotate(c, cv2.ROTATE_90_COUNTERCLOCKWISE)
                lid = f'{i:03d}'
                name = f'{pid}_{lid}.png'
                cv2.imencode('.png', c)[1].tofile(os.path.join(out_img, name))
                fo.write(json.dumps({'set': a.name, 'page_id': pid, 'line_id': lid,
                                     'image': f'images/{name}', 'text': text},
                                    ensure_ascii=False) + '\n')
                n_ok += 1
    print(f'đã cắt {n_ok} dòng | bỏ qua {n_skip} dòng lỗi | thiếu ảnh trang: {n_noimg}')

if __name__ == '__main__':
    main()
