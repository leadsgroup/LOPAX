# Redraws the LOPAX logo as a vector image: an airliner seen from above, four arrows leaving the cabin toward the
# corners, the name and the tagline. Writes LOPAX_Logo.svg (text as outlines) and LOPAX_Logo.png.
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['svg.fonttype'] = 'path'
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, Ellipse

navy, orange = '#1F2A5C', '#E87722'
fig = plt.figure(figsize=(12, 9), dpi=200)
ax  = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1200); ax.set_ylim(900, 0); ax.axis('off')

def arrow(tail, head, width=44, head_width=110, head_length=95):
    tail, head = np.array(tail, float), np.array(head, float)
    d = (head - tail) / np.linalg.norm(head - tail); n = np.array([-d[1], d[0]])
    neck = head - head_length * d
    pts = [tail + n * width / 2, neck + n * width / 2, neck + n * head_width / 2, head, neck - n * head_width / 2, neck - n * width / 2, tail - n * width / 2]
    ax.add_patch(Polygon(pts, closed=True, facecolor=orange, edgecolor='none', zorder=1))

center = (600, 330)
for corner in ((255, 95), (945, 95), (255, 565), (945, 565)):
    arrow(center, corner)

outline = dict(facecolor='white', edgecolor=navy, linewidth=5.5, joinstyle='round', zorder=3)
# wings and tailplane, starboard then mirrored to port
wing = np.array([(566, 285), (345, 405), (332, 418), (338, 440), (566, 395)], float)
tail = np.array([(578, 515), (492, 566), (486, 578), (490, 592), (580, 566)], float)
for surface in (wing, tail):
    for side in (1, -1):
        pts = surface.copy(); pts[:, 0] = 600 + side * (pts[:, 0] - 600)
        ax.add_patch(Polygon(pts, closed=True, **outline))
# engines, ahead of the wing leading edge
for x in (468, 732):
    ax.add_patch(FancyBboxPatch((x - 17, 318), 34, 62, boxstyle='round,pad=0,rounding_size=15', **outline))
# fuselage: rounded nose, constant section, tapered tail cone
y    = np.linspace(0, 1, 60)
nose = [(600 + 36 * np.sqrt(1 - (1 - t)**2), 85 + 75 * t) for t in y]
aft  = [(600 + 36 * (1 - t**1.6), 470 + 140 * t) for t in y]
right = nose + aft
left  = [(1200 - x, yy) for x, yy in reversed(right)]
ax.add_patch(Polygon(right + left, closed=True, **outline))
# flight deck windows
ax.add_patch(Polygon([(582, 118), (600, 108), (618, 118), (612, 128), (588, 128)], closed=True, facecolor=navy, edgecolor='none', zorder=4))

ax.text(600, 742, 'LOPAX', ha='center', va='baseline', fontsize=118, fontweight='heavy', color=navy, family='Arial')
ax.text(600, 822, 'Layout of Passenger Accommodations Optimization', ha='center', va='baseline', fontsize=31.5, fontweight='bold', color=navy, family='Arial')
out = sys.argv[1]
fig.savefig(out + '/LOPAX_Logo.svg', transparent=True)
fig.savefig(out + '/LOPAX_Logo.png', dpi=200, transparent=False, facecolor='white')
print('written')
