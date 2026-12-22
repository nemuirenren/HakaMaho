import os
import math, random
import numpy as np, cv2
import cairocffi as cairo

W, H = 2000, 1500
random.seed(11)
rng = np.random.default_rng(7)

def noise(scale, octaves=5):
    out = np.zeros((H, W), np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = max(2.0, scale / (2 ** o))
        g = rng.random((int(H / s) + 3, int(W / s) + 3)).astype(np.float32)
        big = cv2.resize(g, (int(g.shape[1] * s), int(g.shape[0] * s)), interpolation=cv2.INTER_CUBIC)
        out += amp * (big[:H, :W] - 0.5); tot += amp; amp *= 0.55
    return out / tot

xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
wx = (xx + noise(150, 6) * 130).astype(np.float32)
wy = (yy + noise(150, 6) * 130).astype(np.float32)

coast = [(250,210),(520,140),(800,175),(1090,120),(1390,165),(1660,125),(1860,260),(1885,490),(1825,700),(1910,900),
         (1785,1110),(1570,1185),(1390,1125),(1250,1265),(1040,1330),(865,1265),(765,1150),(625,1180),(485,1300),
         (300,1265),(235,1085),(335,950),(180,825),(135,600),(205,380)]
mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(mask, [np.array(coast, np.int32)], 255)
for (cx, cy, rx, ry) in [(120,1350,48,30),(225,1405,70,34),(420,1420,45,24),(1925,185,34,44),(690,1275,30,20)]:
    cv2.ellipse(mask, (cx, cy), (rx, ry), 20, 0, 360, 255, -1)
land = cv2.remap(mask, wx, wy, cv2.INTER_LINEAR)
land = (land > 127).astype(np.uint8) * 255

names = ["khardun","abu","ithrel","aldrein","oshka","drosmar","merrow","caelmont"]
seeds = {
 "khardun":[(520,260),(760,270),(1000,260),(1250,270)],
 "abu":[(1600,250),(1740,370),(1500,270)],
 "ithrel":[(330,450),(360,650),(310,800),(330,330)],
 "aldrein":[(720,560),(880,700),(760,830),(1000,560),(1070,780),(560,520)],
 "oshka":[(1300,600),(1310,800),(1300,450)],
 "drosmar":[(1590,620),(1700,830),(1620,1000),(1560,500)],
 "merrow":[(420,1120),(350,1010),(580,1040),(220,1400)],
 "caelmont":[(950,1120),(1140,1140),(860,1030),(1330,1050)],
}
best = np.full((H, W), 1e18, np.float32); lab = np.zeros((H, W), np.uint8)
for i, n in enumerate(names):
    for (sx, sy) in seeds[n]:
        d = (wx - sx) ** 2 + (wy - sy) ** 2
        m = d < best; best[m] = d[m]; lab[m] = i

tint = {"khardun":(184,172,150),"abu":(160,150,140),"ithrel":(150,172,118),"aldrein":(206,205,150),
        "oshka":(221,200,138),"drosmar":(213,180,138),"merrow":(188,200,150),"caelmont":(216,206,164)}
col = np.zeros((H, W, 3), np.uint8)
for i, n in enumerate(names):
    col[lab == i] = tint[n]
col = cv2.GaussianBlur(col, (0, 0), 24)
h = noise(220, 6)
gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
shade = np.clip(1.0 + (-(gx + gy)) * 5.0 + noise(14, 3) * 0.10, 0.82, 1.14)
landrgb = np.clip(col.astype(np.float32) * shade[..., None], 0, 255)

dist = cv2.distanceTransform(255 - land, cv2.DIST_L2, 5)
sea = np.zeros((H, W, 3), np.float32)
t = np.clip(dist / 140.0, 0, 1)[..., None]
sea[:] = np.array((178,203,201), np.float32) * (1 - t) + np.array((134,168,178), np.float32) * t
sea *= (1 + noise(300, 4) * 0.12 + noise(8, 2) * 0.05)[..., None]

img = np.where(land[..., None] > 0, landrgb, np.clip(sea, 0, 255)).astype(np.uint8)
buf = np.zeros((H, W, 4), np.uint8)
buf[..., 0] = img[..., 2]; buf[..., 1] = img[..., 1]; buf[..., 2] = img[..., 0]; buf[..., 3] = 255
surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H, data=memoryview(buf.reshape(-1)), stride=W * 4)
c = cairo.Context(surf)
c.set_line_join(cairo.LINE_JOIN_ROUND); c.set_line_cap(cairo.LINE_CAP_ROUND)

def rgb(r, g, b, a=1): c.set_source_rgba(r/255, g/255, b/255, a)
def path(pts, close=False):
    c.new_path(); c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    if close: c.close_path()
def contours(m, minlen=30):
    cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_TC89_L1)
    return [k[:, 0, :].tolist() for k in cs if len(k) > 2 and cv2.arcLength(k, True) > minlen]

# coastal water lines
for d, a in [(9, .55), (21, .32), (36, .18)]:
    ring = (dist <= d).astype(np.uint8) * 255
    for pts in contours(ring, 80):
        inner = [p for p in pts]
        path(inner, True); rgb(74,110,124,a); c.set_line_width(1.6); c.stroke()

# borders
for i, n in enumerate(names):
    m = ((lab == i) & (land > 0)).astype(np.uint8) * 255
    for pts in contours(m, 120):
        path(pts, True)
        if n == "aldrein":
            rgb(150,45,35,.30); c.set_line_width(9); c.set_dash([]); c.stroke_preserve()
        rgb(110,55,40,.75); c.set_line_width(2.2); c.set_dash([12, 8]); c.stroke(); c.set_dash([])
for pts in contours(land, 20):
    path(pts, True); rgb(70,55,40); c.set_line_width(2.6); c.stroke()

# rivers
def wiggle(pts, amp=11, step=14):
    out = []
    for (x0,y0),(x1,y1) in zip(pts, pts[1:]):
        L = math.hypot(x1-x0, y1-y0); n = max(1, int(L/step))
        for k in range(n):
            u = k/n; o = math.sin((len(out))*0.75)*amp*0.6 + random.uniform(-amp,amp)*0.45
            nx, ny = -(y1-y0)/L, (x1-x0)/L
            out.append((x0+(x1-x0)*u+nx*o, y0+(y1-y0)*u+ny*o))
    out.append(pts[-1]); return out
rivers = [
 [(800,345),(850,470),(825,590),(875,715),(810,830),(720,930),(690,1060),(660,1200)],
 [(1270,345),(1215,470),(1185,610),(1205,750),(1170,900),(1235,1030),(1245,1150),(1270,1285)],
 [(470,300),(420,420),(330,520),(300,640),(215,700),(130,690)],
 [(1620,470),(1570,580),(1625,720),(1610,860),(1700,990),(1810,1140)],
]
river_pts = []
for r in rivers:
    p = wiggle(r); river_pts += p
    n = len(p)
    for k in range(n-1):
        if not land[int(min(H-1,p[k][1])), int(min(W-1,p[k][0]))]: continue
        path(p[k:k+2]); rgb(82,128,152); c.set_line_width(2 + 5.0*k/n); c.stroke()

labels = []
def font(size, bold=False, italic=False, fam="Crimson Text"):
    c.select_font_face(fam, cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
                       cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size)
def twidth(s, sp): return sum(c.text_extents(ch)[4] + sp for ch in s) - sp
def label(s, x, y, size, bold=False, italic=False, sp=0, color=(52,36,24), halo=(236,226,196), angle=0, anchor="mid"):
    labels.append((s,x,y,size,bold,italic,sp,color,halo,angle,anchor))
    font(size,bold,italic); w = twidth(s, sp)
def draw_label(s,x,y,size,bold,italic,sp,color,halo,angle,anchor):
    font(size,bold,italic); w = twidth(s, sp)
    c.save(); c.translate(x, y); c.rotate(angle)
    px = -w/2 if anchor == "mid" else 0
    c.new_path(); cur = px
    for ch in s:
        c.move_to(cur, 0); c.text_path(ch); cur += c.text_extents(ch)[4] + sp
    if halo:
        rgb(*halo, .88); c.set_line_width(max(4, size*0.22)); c.stroke_preserve()
    rgb(*color); c.fill(); c.restore()
def box_of(l):
    s,x,y,size,bold,italic,sp,color,halo,angle,anchor = l
    font(size,bold,italic); w = twidth(s, sp)
    if angle: return (x-size, y-w/2, x+size, y+w/2)
    x0 = x-w/2 if anchor == "mid" else x
    return (x0-8, y-size*0.85, x0+w+8, y+size*0.35)

big = dict(bold=True, sp=4)
label("BENTENG KHARDUN", 850, 225, 40, **big)
label("Pegunungan Khardun", 1010, 410, 27, italic=True)
label("TANAH ABU", 1640, 262, 36, **big); label("bangsa Demon", 1640, 298, 26, italic=True)
label("DEWAN ITHREL", 385, 570, 36, **big); label("Hutan Ithrel", 370, 860, 30, italic=True)
label("KERAJAAN", 690, 600, 44, **big); label("ALDREIN", 690, 650, 52, bold=True, sp=9)
label("PADANG", 1330, 580, 32, **big); label("OSHKA", 1330, 620, 32, **big)
label("KEKAISARAN", 1665, 615, 36, **big); label("DROSMAR", 1665, 665, 44, bold=True, sp=7)
label("SERIKAT MERROW", 455, 1085, 34, **big)
label("TAKHTA SUCI", 1040, 1045, 34, **big); label("CAELMONT", 1040, 1090, 38, bold=True, sp=6)
label("Wilayah Rosvalde", 1050, 768, 29, italic=True)
label("Sungai Caer", 718, 880, 24, italic=True, color=(40,82,104))
label("Sungai Rhessa", 1115, 955, 24, italic=True, color=(40,82,104))
sea_kw = dict(italic=True, sp=5, color=(45,78,90), halo=None)
label("Laut Utara", 1050, 80, 38, **sea_kw)
label("Laut Selatan", 800, 1440, 40, **sea_kw)
label("Laut Barat", 80, 760, 38, angle=-math.pi/2, **sea_kw)
label("Laut Timur", 1945, 410, 34, angle=math.pi/2, **sea_kw)

cities = [("Caerlind",905,715,"capital",14,8),("Kharvenn",1650,780,"capital",-50,48),
          ("Lindel",1125,800,"mc",15,9),("Kota Suci",1010,1180,"town",15,9),
          ("Bandar Merrow",500,1215,"town",14,-12),("Gerbang Khardun",640,350,"town",14,28)]
for n,x,y,k,dx,dy in cities:
    label(n, x+dx, y+dy, 30 if k != "town" else 26, bold=True, anchor="left")
wells = [(1320,715),(1365,860),(1610,370),(1735,405),(1530,345),(300,760)]

blocked = [box_of(l) for l in labels]
def free(x, y, w, hh, rivers_gap=20):
    for (x0,y0,x1,y1) in blocked:
        if x+w > x0 and x-w < x1 and y+4 > y0 and y-hh < y1: return False
    for (px,py) in river_pts:
        if abs(px-x) < w*0.8+rivers_gap*0.5 and -hh*0.8 < py-y < 10: return False
    for (px,py) in wells + [(cx,cy) for _,cx,cy,*_ in cities]:
        if abs(px-x) < w+22 and abs(py-y+hh/2) < hh/2+22: return False
    for dx in (-w, 0, w):
        ix, iy = int(x+dx), int(y)
        if not (0 <= ix < W and 0 <= iy < H) or not land[iy, ix]: return False
    return True

def scatter(cx, cy, rx, ry, n, w, hh, gap, region=None, avoid=None):
    got = []; tries = 0
    while len(got) < n and tries < n*30:
        tries += 1
        a, r = random.uniform(0, 2*math.pi), math.sqrt(random.random())
        x, y = cx + rx*r*math.cos(a), cy + ry*r*math.sin(a)
        if any((x-a_)**2 + ((y-b_)*1.4)**2 < gap*gap for a_,b_ in got): continue
        if not free(x, y, w, hh): continue
        if region and names[lab[int(y), int(x)]] not in region: continue
        got.append((x, y))
    return got

def mountain(x, y, s, snow=True, ash=False):
    l, peak, r = (x-s*0.75, y), (x+random.uniform(-.1,.1)*s, y-s), (x+s*0.75, y)
    base = (150,140,132) if ash else (182,163,132)
    path([l, peak, r], True); rgb(*base); c.fill()
    path([peak, r, (x+s*0.12, y)], True); rgb(112,96,80); c.fill()
    if snow and s > 40:
        px, py = peak
        path([(px-s*0.22, py+s*0.29), peak, (px+s*0.23, py+s*0.3), (px+s*0.07, py+s*0.22), (px-s*0.04, py+s*0.33)], True)
        rgb(244,240,230); c.fill()
    path([l, peak, r]); rgb(66,50,36); c.set_line_width(2); c.stroke()

mts = []
def ridge(cx, cy, rx, ry, n, smin, smax, **kw):
    for x, y in scatter(cx, cy, rx, ry, n, smin*0.5, smin, smin*0.82):
        mts.append((y, x, random.uniform(smin, smax), kw))
ridge(850, 300, 560, 80, 95, 34, 76)
ridge(470, 260, 180, 60, 22, 30, 58)
ridge(1290, 310, 170, 70, 22, 30, 60)
ridge(1640, 455, 200, 45, 18, 28, 50, ash=True)
ridge(1720, 210, 140, 60, 8, 22, 36, ash=True, snow=False)
ridge(1420, 1080, 130, 55, 10, 20, 32, snow=False)
for y, x, s, kw in sorted(mts, key=lambda m: m[0]): mountain(x, y, s, **kw)

def tree(x, y, s, dark):
    rgb(70,52,34); c.set_line_width(2); path([(x,y),(x,y-s*0.5)]); c.stroke()
    c.new_path(); c.arc(x, y-s*0.85, s*0.55, 0, 2*math.pi)
    rgb(*((74,108,66) if dark else (112,138,78))); c.fill_preserve()
    rgb(46,66,38); c.set_line_width(1.3); c.stroke()

trees = [(y, x, random.uniform(13,21), True) for x, y in scatter(330, 640, 260, 380, 720, 8, 22, 16, region={"ithrel"})]
for (cx,cy,rx,ry,n) in [(610,760,110,80,70),(520,470,120,70,55),(1330,1150,90,60,40),(330,1180,90,70,35),(1770,930,80,90,40),(930,470,90,40,25)]:
    trees += [(y, x, random.uniform(12,18), False) for x, y in scatter(cx,cy,rx,ry,n,8,20,17)]
for y, x, s, d in sorted(trees): tree(x, y, s, d)

c.set_line_width(1.8)
for x, y in scatter(1320, 720, 170, 360, 170, 9, 12, 30, region={"oshka"}):
    rgb(128,106,48,.85)
    for dx, dy in [(-6,-9),(0,-12),(6,-9)]:
        path([(x,y),(x+dx,y+dy)]); c.stroke()
for x, y in scatter(1640, 340, 260, 160, 150, 10, 12, 26, region={"abu"}):
    rgb(78,68,62,.65)
    path([(x-8,y),(x-1,y-5),(x+3,y+1),(x+10,y-4)]); c.stroke()
for (cx,cy) in [(980,640),(760,720),(960,860),(1590,880),(1730,720),(900,1190),(540,950)]:
    for x, y in scatter(cx, cy, 70, 45, 7, 16, 18, 36):
        c.save(); c.translate(x, y); c.rotate(random.uniform(-.25,.25))
        rgb(196,170,92,.55); c.rectangle(-14,-10,28,18); c.fill()
        rgb(128,100,46,.7); c.set_line_width(1)
        for k in range(-9, 10, 6): path([(-14,k*0.9),(14,k*0.9)]); c.stroke()
        c.restore()

def well(x, y, s=1.0):
    g = cairo.RadialGradient(x, y, 2, x, y, 26*s)
    g.add_color_stop_rgba(0, .55, .85, 1, .95); g.add_color_stop_rgba(1, .2, .45, .9, 0)
    c.set_source(g); c.new_path(); c.arc(x, y, 26*s, 0, 2*math.pi); c.fill()
    path([(x,y-12*s),(x+8*s,y),(x,y+12*s),(x-8*s,y)], True)
    rgb(60,110,200); c.fill_preserve(); rgb(20,40,90); c.set_line_width(1.6); c.stroke()
for x, y in wells: well(x, y)

def star(x, y, r):
    pts = [(x+(r if k%2==0 else r*.45)*math.sin(k*math.pi/5), y-(r if k%2==0 else r*.45)*math.cos(k*math.pi/5)) for k in range(10)]
    path(pts, True); rgb(150,40,30); c.fill()
def castle(x, y, kind):
    if kind == "mc":
        c.new_path(); c.arc(x,y,9,0,2*math.pi); rgb(196,42,30); c.fill_preserve(); rgb(255,245,220); c.set_line_width(3); c.stroke(); return
    if kind == "capital":
        c.new_path(); c.arc(x,y,15,0,2*math.pi); rgb(244,234,205); c.fill_preserve(); rgb(52,36,24); c.set_line_width(2.5); c.stroke(); star(x,y,11); return
    path([(x-11,y+8),(x-11,y-8),(x-6,y-8),(x-6,y-3),(x-2,y-3),(x-2,y-11),(x+3,y-11),(x+3,y-3),(x+7,y-3),(x+7,y-8),(x+12,y-8),(x+12,y+8)], True)
    rgb(244,234,205); c.fill_preserve(); rgb(52,36,24); c.set_line_width(2); c.stroke()
for n,x,y,k,dx,dy in cities: castle(x, y, k)

for l in labels: draw_label(*l)

# title
def panel(x, y, w, hh):
    c.rectangle(x, y, w, hh); rgb(240,229,197,.95); c.fill()
    for inset, lw in [(0,3),(8,1.2)]:
        c.rectangle(x+inset, y+inset, w-2*inset, hh-2*inset); rgb(78,56,36); c.set_line_width(lw); c.stroke()
panel(40, 36, 470, 92)
draw_label("BENUA ELVARIS", 275, 96, 44, True, False, 5, (52,36,24), None, 0, "mid")

panel(1560, 1225, 405, 245)
draw_label("Keterangan", 1762, 1263, 29, True, False, 1, (52,36,24), None, 0, "mid")
rows = [("capital","Ibu kota"),("town","Kota atau benteng"),("mc","Desa Lindel (awal cerita)"),("well","Sumur mana"),("border","Batas wilayah")]
for i,(k,s) in enumerate(rows):
    x, y = 1600, 1298 + i*36
    if k == "well": well(x, y, .75)
    elif k == "border":
        c.set_dash([9,6]); rgb(110,55,40); c.set_line_width(2.5); path([(x-18,y),(x+18,y)]); c.stroke(); c.set_dash([])
    else:
        c.save(); c.translate(x, y); c.scale(.85,.85); castle(0,0,k); c.restore()
    draw_label(s, 1632, y+8, 25, False, False, 0, (52,36,24), None, 0, "left")

# compass
cx, cy = 1440, 1370
c.new_path(); c.arc(cx,cy,46,0,2*math.pi); rgb(78,56,36,.8); c.set_line_width(1.5); c.stroke()
for k in range(4):
    a = k*math.pi/2
    tip = (cx+66*math.sin(a), cy-66*math.cos(a))
    s1 = (cx+12*math.sin(a+math.pi/2), cy-12*math.cos(a+math.pi/2))
    s2 = (cx+12*math.sin(a-math.pi/2), cy-12*math.cos(a-math.pi/2))
    path([(cx,cy),s1,tip],True); rgb(78,56,36); c.fill()
    path([(cx,cy),s2,tip],True); rgb(240,229,197); c.fill_preserve(); rgb(78,56,36); c.set_line_width(1); c.stroke()
draw_label("U", cx, cy-74, 30, True, False, 0, (52,36,24), (236,226,196), 0, "mid")

sx, sy = 1080, 1400
for k in range(4):
    c.rectangle(sx+k*62.5, sy, 62.5, 10); rgb(*((52,36,24) if k%2==0 else (240,229,197))); c.fill()
c.rectangle(sx, sy, 250, 10); rgb(52,36,24); c.set_line_width(1.5); c.stroke()
draw_label("0", sx, sy+36, 23, False, False, 0, (35,50,56), None, 0, "mid")
draw_label("400 km", sx+250, sy+36, 23, False, False, 0, (35,50,56), None, 0, "mid")

c.rectangle(12,12,W-24,H-24); rgb(70,52,34); c.set_line_width(6); c.stroke()
c.rectangle(24,24,W-48,H-48); c.set_line_width(1.5); c.stroke()
surf.flush()
cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "01-dunia", "peta-benua-elvaris.png"), buf[..., :3])
print("ok")
