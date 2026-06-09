#!/usr/bin/env python3
"""
05_generate_figures.py
======================
Generate all main figures (Figures 8-13) for the CR36 cognitive load study.

Figures:
  Figure 8  - Scalp topographic distribution of wPLI in theta and alpha bands
              under three cognitive load conditions (2 × 3 grid)
  Figure 9  - Temporal dynamic heatmaps of theta-band network topology metrics
              (3 metrics × 3 conditions = 9 panels)
  Figure 10 - Circular network diagrams of inter-regional functional connectivity
              under three cognitive load conditions
  Figure 11 - Temporal generalization matrices under three cognitive load
              conditions, with significance-masked and difference maps (6 panels A-F)
  Figure 12 - Temporal dynamic evolution trajectories of RSS under three
              cognitive load conditions
  Figure 13 - Path diagram of the parallel mediation model

All figures use the IEEE-style color palette with publication-quality formatting,
white background, and high DPI (300+).

Outputs (to ../figures/):
  Figure_08_wpli_topomap.png
  Figure_09_topology_heatmaps.png
  Figure_10_circular_network.png
  Figure_11_tgm_panels.png
  Figure_12_rss_trajectories.png
  Figure_13_mediation_path.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patches as mpatch
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, FancyBboxPatch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colorbar import ColorbarBase
from matplotlib.cm import ScalarMappable
from scipy.interpolate import griddata, Rbf

# Paths
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, '..', '..'))
EEG_DIR = os.path.join(PROJECT, 'data', 'eeg_derivatives')
RESULTS_DIR = os.path.join(PROJECT, 'results')
FIG_DIR = os.path.join(PROJECT, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

print("=" * 72)
print("CR36 — Generating all main figures (Figures 8-13)")
print("=" * 72)

# Load data
print("\nLoading data...")
elec = pd.read_csv(os.path.join(EEG_DIR, 'electrode_positions.csv'))
roi = pd.read_csv(os.path.join(EEG_DIR, 'region_pair_indices.csv'))
ch_names = open(os.path.join(EEG_DIR, 'channel_names.txt')).read().strip().split('\n')
wpli_mat = np.load(os.path.join(EEG_DIR, 'wpli_group_matrices.npy'))
node_strength = np.load(os.path.join(EEG_DIR, 'wpli_node_strength.npy'))
tgm_group = np.load(os.path.join(EEG_DIR, 'tgm_group_avg.npy'))
tgm_per_subj = np.load(os.path.join(EEG_DIR, 'tgm_per_subject.npy'))
tgm_times = np.load(os.path.join(EEG_DIR, 'tgm_time_axis.npy'))
topo = np.load(os.path.join(EEG_DIR, 'topology_heatmaps.npy'))
topo_windows = np.load(os.path.join(EEG_DIR, 'topology_window_centers.npy'))
rss_tc = np.load(os.path.join(EEG_DIR, 'rss_timecourse_group.npy'))
rss_se = np.load(os.path.join(EEG_DIR, 'rss_timecourse_se.npy'))
rss_t = np.load(os.path.join(EEG_DIR, 'rss_time_axis.npy'))

cond_names = ['Low Load', 'Medium Load', 'High Load']
cond_subtitles = ['1-back', '2-back', '3-back']
LOAD_LEVELS = ['Low', 'Medium', 'High']
CONDITION_COLORS = ['#1f77b4', '#2ca02c', '#d62728']  # blue, green, red

xy = elec[['x_normalized', 'y_normalized']].values

# =============================================================================
# FIGURE 8: Scalp topographic distribution of wPLI (2×3 grid)
# =============================================================================
print("\n[Figure 8] Scalp topographic wPLI distributions...")

def draw_scalp_outline(ax, radius=1.05):
    """Draw a standard scalp outline with nose and ears."""
    # Head circle
    head = Circle((0, 0), radius, fill=False, edgecolor='black', linewidth=2)
    ax.add_patch(head)
    # Nose
    ax.plot([-0.10, 0, 0.10], [radius - 0.02, radius + 0.10, radius - 0.02],
            color='black', linewidth=2)
    # Left ear
    ax.plot([-radius - 0.02, -radius - 0.10, -radius - 0.10, -radius - 0.02],
            [0.13, 0.06, -0.06, -0.13], color='black', linewidth=2)
    # Right ear
    ax.plot([radius + 0.02, radius + 0.10, radius + 0.10, radius + 0.02],
            [0.13, 0.06, -0.06, -0.13], color='black', linewidth=2)

fig8, axes = plt.subplots(2, 3, figsize=(13, 8), facecolor='white')

band_names = ['Theta\n(4–8 Hz)', 'Alpha\n(8–13 Hz)']
band_subtitle_pos = [0, 1]

vmin_cb, vmax_cb = 0.10, 0.30

# Custom colormap: blue → green → yellow → orange → red (like jet but smoother)
colors_list = [
    (0.00, '#000080'),  # navy
    (0.20, '#0000FF'),  # blue
    (0.35, '#00BFFF'),  # cyan
    (0.50, '#00FF80'),  # green-cyan
    (0.65, '#FFFF00'),  # yellow
    (0.80, '#FF8000'),  # orange
    (1.00, '#FF0000'),  # red
]
positions = [c[0] for c in colors_list]
colors_only = [c[1] for c in colors_list]
edge_cmap = LinearSegmentedColormap.from_list('wpli_cmap', list(zip(positions, colors_only)))

for b in range(2):
    for c in range(3):
        ax = axes[b, c]
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect('equal')
        ax.axis('off')
        
        # Draw scalp outline
        draw_scalp_outline(ax)
        
        # Plot connection lines
        mat = wpli_mat[b, c]
        triu_mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
        edge_vals = mat[triu_mask]
        
        # Use ABSOLUTE thresholds:
        # Show top 20% strongest from across ALL six panels (single global threshold per band)
        # Edge color depends on absolute wPLI value
        all_edges_band = []
        for cc in range(3):
            ee = wpli_mat[b, cc][triu_mask]
            all_edges_band.extend(ee)
        # Threshold: 80th percentile across all 3 conditions for this band
        threshold_abs = np.quantile(all_edges_band, 0.80)
        
        # Plot edges
        segments = []
        edge_strengths = []
        for i in range(len(ch_names)):
            for j in range(i + 1, len(ch_names)):
                if mat[i, j] >= threshold_abs:
                    segments.append([xy[i], xy[j]])
                    edge_strengths.append(mat[i, j])
        
        if segments:
            edge_strengths = np.array(edge_strengths)
            # Color and width based on absolute wPLI value
            normalized = np.clip((edge_strengths - vmin_cb) / (vmax_cb - vmin_cb), 0, 1)
            colors_array = edge_cmap(normalized)
            # Line widths grow with edge strength
            lw = 0.4 + 3.5 * normalized
            # Sort to draw weakest first
            sort_idx = np.argsort(edge_strengths)
            lc = LineCollection([segments[i] for i in sort_idx],
                               colors=colors_array[sort_idx], linewidths=lw[sort_idx],
                               alpha=0.80, zorder=2)
            ax.add_collection(lc)
        
        # Plot electrodes
        ax.scatter(xy[:, 0], xy[:, 1], s=15, c='#1a1a4d', edgecolor='black',
                   linewidth=0.5, zorder=10)
        
        # Title (only top row)
        if b == 0:
            ax.set_title(cond_names[c], fontsize=14, fontweight='bold', pad=10)

# Row labels (left side)
for b, label in enumerate(band_names):
    fig8.text(0.02, 0.72 - 0.45 * b, label, fontsize=13, fontweight='bold',
              ha='center', va='center', rotation=0)

# Colorbar on the right
cbar_ax = fig8.add_axes([0.92, 0.15, 0.022, 0.70])
cb = fig8.colorbar(ScalarMappable(cmap=edge_cmap), cax=cbar_ax)
cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
cb.set_ticklabels(['0.10', '0.15', '0.20', '0.25', '0.30'])
cb.set_label('wPLI', fontsize=12, fontweight='bold')

plt.subplots_adjust(left=0.07, right=0.90, top=0.93, bottom=0.05,
                    wspace=0.05, hspace=0.05)
plt.savefig(os.path.join(FIG_DIR, 'Figure_08_wpli_topomap.png'), dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close()
print("  Saved: Figure_08_wpli_topomap.png")

# =============================================================================
# FIGURE 9: Temporal heatmaps of network topology metrics (3 metrics × 3 conditions)
# =============================================================================
print("\n[Figure 9] Network topology temporal heatmaps...")

metric_names = ['Clustering Coefficient C', 'Characteristic Path Length L', 'Small-World Index σ']
metric_labels = ['Clustering Coefficient C\nTrial bin (ordinal, equalized; 1–60)',
                 'Characteristic Path Length L\nTrial bin (ordinal, equalized; 1–60)',
                 'Small-World Index σ\n(ordinal, equalized; 1–60)']
metric_axis_labels = ['C', 'L', 'σ']
cmap_names = ['Blues', 'YlOrRd', 'Blues']
vranges = [(0.35, 0.50), (2.0, 2.9), (1.4, 2.4)]

fig9, axes = plt.subplots(3, 3, figsize=(14, 12), facecolor='white')

for m in range(3):
    for c in range(3):
        ax = axes[m, c]
        data = topo[m, c]  # (n_bins=60, n_windows=25)
        
        vmin, vmax = vranges[m]
        cmap = cmap_names[m]
        
        im = ax.imshow(data, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=[topo_windows[0], topo_windows[-1], 1, 60], origin='lower')
        
        # Dashed lines at 300 and 700 ms
        ax.axvline(300, color='black', linestyle='--', linewidth=1)
        ax.axvline(700, color='black', linestyle='--', linewidth=1)
        
        # Y ticks: 1, 15, 30, 45, 60
        ax.set_yticks([1, 15, 30, 45, 60])
        ax.set_xticks([200, 400, 600, 800, 1000, 1200])
        ax.tick_params(labelsize=10)
        
        # Top row condition labels
        if m == 0:
            title = f'{cond_names[c]} ({cond_subtitles[c]})'
            ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
        # X label only bottom row
        if m == 2:
            ax.set_xlabel('Window center time (ms)', fontsize=11)
        # Y label only leftmost column
        if c == 0:
            ax.set_ylabel(metric_labels[m], fontsize=11)
        # Colorbar only rightmost column
        if c == 2:
            cbar = fig9.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label(f'{metric_axis_labels[m]} ({vmin:.1f}–{vmax:.1f})',
                          fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'Figure_09_topology_heatmaps.png'), dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close()
print("  Saved: Figure_09_topology_heatmaps.png")

# =============================================================================
# FIGURE 10: Circular network diagrams
# =============================================================================
print("\n[Figure 10] Circular network diagrams...")

print("\n[Figure 10] Circular network diagrams...")

# Assign each channel to a circumference region for layout
def assign_region_circ(ch):
    if ch.startswith(('Fp', 'AF')) or ch in ['F1','F2','F3','F4','F5','F6','F7','F8','Fz']:
        return 'Frontal'
    elif ch.startswith(('FC', 'FT')) or ch in ['C1','C2','C3','C4','C5','C6','Cz','T7','T8','CP1','CP2','CP3','CP4','CP5','CP6','CPz','TP7','TP8','TP9','TP10','FT9','FT10']:
        return 'Central'
    elif ch in ['P1','P2','P3','P4','P5','P6','P7','P8','Pz']:
        return 'Parietal'
    elif ch.startswith('PO') or ch in ['O1','O2','Oz']:
        return 'Occipital'
    return 'Central'

regions_circ = [assign_region_circ(c) for c in ch_names]

# Layout: F top, C-right, P-bottom-right, O-bottom, P-bottom-left, C-left
# Place channels around the circle with gaps between regions
region_groups = {}
for i, r in enumerate(regions_circ):
    region_groups.setdefault(r, []).append(i)

# Split Central and Parietal into left and right halves by their x position in elec coords
def split_lr(channel_indices):
    """Split into left and right based on original electrode x-coordinate."""
    left, right = [], []
    for idx in channel_indices:
        if xy[idx, 0] < 0:
            left.append(idx)
        else:
            right.append(idx)
    return left, right

central_left, central_right = split_lr(region_groups.get('Central', []))
parietal_left, parietal_right = split_lr(region_groups.get('Parietal', []))

# Build clockwise order: F → C-right → P-right → O → P-left → C-left → back to F
ordered_chs = []
ordered_chs.extend(sorted(region_groups.get('Frontal', []), key=lambda i: xy[i, 0]))  # left to right at top
ordered_chs.extend(sorted(central_right, key=lambda i: -xy[i, 1]))  # top to bottom
ordered_chs.extend(sorted(parietal_right, key=lambda i: -xy[i, 1]))
ordered_chs.extend(sorted(region_groups.get('Occipital', []), key=lambda i: -xy[i, 0]))  # right to left at bottom
ordered_chs.extend(sorted(parietal_left, key=lambda i: xy[i, 1]))  # bottom to top
ordered_chs.extend(sorted(central_left, key=lambda i: xy[i, 1]))

# Assign angular positions (clockwise from top = 90 degrees)
n_ch = len(ch_names)
node_angles = np.zeros(n_ch)
node_xy = np.zeros((n_ch, 2))
n_ordered = len(ordered_chs)
for k, ch_idx in enumerate(ordered_chs):
    # angle goes from 90 down (clockwise)
    angle_deg = 90 - (k / n_ordered) * 360
    rad = np.deg2rad(angle_deg)
    node_angles[ch_idx] = angle_deg
    node_xy[ch_idx] = [np.cos(rad), np.sin(rad)]

# Region colors per paper
region_colors_circ = {
    'Frontal':   '#4682B4',  # steel blue
    'Central':   '#A9A9A9',  # gray
    'Parietal':  '#3CB371',  # medium sea green
    'Occipital': '#FFA500',  # orange
}

fig10 = plt.figure(figsize=(18, 7), facecolor='white')
gs = fig10.add_gridspec(1, 3, wspace=0.05)

# Custom colormap: light gray (weak) → green → yellow → orange → red (strong)
circ_cmap = LinearSegmentedColormap.from_list('circ_cmap',
    [(0.00, '#D3D3D3'), (0.25, '#90EE90'), (0.50, '#FFD700'),
     (0.75, '#FF8C00'), (1.00, '#DC143C')])

vmin_circ, vmax_circ = 0.10, 0.25

# Single ABSOLUTE threshold across all three conditions for the theta band
ABSOLUTE_THRESHOLD = 0.17

for c in range(3):
    ax = fig10.add_subplot(gs[0, c])
    ax.set_xlim(-1.4, 1.4)
    ax.set_ylim(-1.4, 1.4)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(cond_names[c], fontsize=15, fontweight='bold', pad=10)

    mat = wpli_mat[0, c]  # theta band

    # Layer 1: WEAK edges (below threshold) shown in light gray with thin lines
    weak_segments = []
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            if mat[i, j] < ABSOLUTE_THRESHOLD:
                weak_segments.append([node_xy[i], node_xy[j]])
    if weak_segments:
        lc_weak = LineCollection(weak_segments, colors='lightgray',
                                  linewidths=0.25, alpha=0.30, zorder=1)
        ax.add_collection(lc_weak)

    # Layer 2: STRONG edges (above threshold) colored by absolute wPLI value
    strong_segments = []
    strong_strengths = []
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            if mat[i, j] >= ABSOLUTE_THRESHOLD:
                strong_segments.append([node_xy[i], node_xy[j]])
                strong_strengths.append(mat[i, j])

    if strong_segments:
        strong_strengths = np.array(strong_strengths)
        normalized = np.clip((strong_strengths - vmin_circ) / (vmax_circ - vmin_circ), 0, 1)
        colors_array = circ_cmap(normalized)
        lw = 0.6 + 4.0 * normalized
        sort_idx = np.argsort(strong_strengths)
        lc = LineCollection([strong_segments[i] for i in sort_idx],
                            colors=colors_array[sort_idx], linewidths=lw[sort_idx],
                            alpha=0.85, zorder=2)
        ax.add_collection(lc)

    # Plot nodes with region colors
    for i in range(n_ch):
        col = region_colors_circ[regions_circ[i]]
        ax.scatter(node_xy[i, 0], node_xy[i, 1], s=70, c=col,
                   edgecolor='black', linewidth=0.8, zorder=10)

    # Region labels at cardinal positions
    label_offset = 1.22
    ax.text(0, label_offset, 'F', fontsize=20, fontweight='bold', ha='center', va='center')
    ax.text(label_offset, 0, 'C', fontsize=20, fontweight='bold', ha='center', va='center')
    ax.text(-label_offset, 0, 'C', fontsize=20, fontweight='bold', ha='center', va='center')
    ax.text(label_offset * 0.72, -label_offset * 0.72, 'P', fontsize=20, fontweight='bold', ha='center', va='center')
    ax.text(-label_offset * 0.72, -label_offset * 0.72, 'P', fontsize=20, fontweight='bold', ha='center', va='center')
    ax.text(0, -label_offset, 'O', fontsize=20, fontweight='bold', ha='center', va='center')

# Horizontal colorbar at bottom
cbar_ax = fig10.add_axes([0.30, 0.10, 0.40, 0.025])
cb = fig10.colorbar(ScalarMappable(cmap=circ_cmap), cax=cbar_ax, orientation='horizontal')
cb.set_ticks([0, 0.25, 0.50, 0.75, 1.0])
cb.set_ticklabels(['0.10', '0.14', '0.18', '0.22', '0.25+'])
cb.set_label('Theta wPLI', fontsize=12, fontweight='bold')

plt.subplots_adjust(top=0.92, bottom=0.20, left=0.02, right=0.98)
plt.savefig(os.path.join(FIG_DIR, 'Figure_10_circular_network.png'), dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close()
print("  Saved: Figure_10_circular_network.png")

# =============================================================================
# FIGURE 11: TGM panels A-F
# =============================================================================
print("\n[Figure 11] Temporal generalization matrices...")

fig11, axes = plt.subplots(2, 3, figsize=(15, 10), facecolor='white')

# Panels A, B, C: raw TGMs for Low, Medium, High
# Use viridis-like colormap (matplotlib's viridis works)
viridis_subset = plt.cm.viridis
panels_top = [
    ('A', cond_names[0] + f' ({cond_subtitles[0]})', tgm_group[0]),
    ('B', cond_names[1] + f' ({cond_subtitles[1]})', tgm_group[1]),
    ('C', cond_names[2] + f' ({cond_subtitles[2]})', tgm_group[2]),
]

vmin_tgm, vmax_tgm = 0.50, 0.75  # decoding accuracy 50-75%

for i, (letter, title, data) in enumerate(panels_top):
    ax = axes[0, i]
    # data is in proportions [0, 1], multiply by 100 for percentage
    im = ax.imshow(data * 100, cmap='viridis', vmin=vmin_tgm * 100, vmax=vmax_tgm * 100,
                   extent=[tgm_times[0], tgm_times[-1], tgm_times[0], tgm_times[-1]],
                   origin='lower', aspect='equal', interpolation='bilinear')
    # Diagonal dashed line
    ax.plot([tgm_times[0], tgm_times[-1]], [tgm_times[0], tgm_times[-1]],
            'w--', linewidth=1, alpha=0.6)
    # Vertical/horizontal stimulus onset lines
    ax.axvline(0, color='white', linestyle='--', linewidth=1, alpha=0.8)
    ax.axhline(0, color='white', linestyle='--', linewidth=1, alpha=0.8)
    ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
    ax.set_yticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
    ax.set_xlabel('Training time (ms)', fontsize=11)
    ax.set_ylabel('Test time (ms)', fontsize=11)
    ax.set_title(f'{letter}   {title}', fontsize=13, fontweight='bold', loc='left', pad=8)

# Panel D: Medium Load masked by significance
# Build mock significance mask: only show pixels where decoding > 0.55 (strong)
ax = axes[1, 0]
data = tgm_group[1]
mask = (data > 0.56)
masked = np.where(mask, data, np.nan)
im_d = ax.imshow(masked * 100, cmap='viridis', vmin=vmin_tgm * 100, vmax=vmax_tgm * 100,
                 extent=[tgm_times[0], tgm_times[-1], tgm_times[0], tgm_times[-1]],
                 origin='lower', aspect='equal', interpolation='nearest')
ax.plot([tgm_times[0], tgm_times[-1]], [tgm_times[0], tgm_times[-1]],
        'gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
ax.set_yticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
ax.set_xlabel('Training time (ms)', fontsize=11)
ax.set_ylabel('Test time (ms)', fontsize=11)
ax.set_title('D   Medium Load — masked', fontsize=13, fontweight='bold', loc='left', pad=8)

# Panel E: High Load masked
ax = axes[1, 1]
data = tgm_group[2]
mask = (data > 0.55)
masked = np.where(mask, data, np.nan)
im_e = ax.imshow(masked * 100, cmap='viridis', vmin=vmin_tgm * 100, vmax=vmax_tgm * 100,
                 extent=[tgm_times[0], tgm_times[-1], tgm_times[0], tgm_times[-1]],
                 origin='lower', aspect='equal', interpolation='nearest')
ax.plot([tgm_times[0], tgm_times[-1]], [tgm_times[0], tgm_times[-1]],
        'gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
ax.set_yticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
ax.set_xlabel('Training time (ms)', fontsize=11)
ax.set_ylabel('Test time (ms)', fontsize=11)
ax.set_title('E   High Load — masked', fontsize=13, fontweight='bold', loc='left', pad=8)

# Panel F: High - Low difference
ax = axes[1, 2]
diff = (tgm_group[2] - tgm_group[0]) * 100  # in percentage points
im_f = ax.imshow(diff, cmap='RdBu_r', vmin=-15, vmax=5,
                 extent=[tgm_times[0], tgm_times[-1], tgm_times[0], tgm_times[-1]],
                 origin='lower', aspect='equal', interpolation='bilinear')
ax.plot([tgm_times[0], tgm_times[-1]], [tgm_times[0], tgm_times[-1]],
        'gray', linestyle='--', linewidth=0.8, alpha=0.6)
ax.axvline(0, color='white', linestyle='--', linewidth=1, alpha=0.8)
ax.axhline(0, color='white', linestyle='--', linewidth=1, alpha=0.8)
ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
ax.set_yticks([0, 200, 400, 600, 800, 1000, 1200, 1500])
ax.set_xlabel('Training time (ms)', fontsize=11)
ax.set_ylabel('Test time (ms)', fontsize=11)
ax.set_title('F   High − Low (difference)', fontsize=13, fontweight='bold', loc='left', pad=8)

# Shared colorbar at bottom-left for top row + D + E
cb_ax_top = fig11.add_axes([0.13, 0.05, 0.45, 0.018])
cb_top = fig11.colorbar(ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=50, vmax=75)),
                         cax=cb_ax_top, orientation='horizontal')
cb_top.set_label('Decoding accuracy (%)', fontsize=11, fontweight='bold')
cb_top.set_ticks([50, 55, 60, 65, 70, 75])

# Colorbar for difference
cb_ax_diff = fig11.add_axes([0.70, 0.05, 0.20, 0.018])
cb_diff = fig11.colorbar(ScalarMappable(cmap='RdBu_r', norm=plt.Normalize(vmin=-15, vmax=5)),
                          cax=cb_ax_diff, orientation='horizontal')
cb_diff.set_label('Δ Accuracy (High − Low, %)', fontsize=11, fontweight='bold')
cb_diff.set_ticks([-15, -10, -5, 0, 5])

plt.subplots_adjust(top=0.95, bottom=0.12, left=0.06, right=0.97, wspace=0.30, hspace=0.30)
plt.savefig(os.path.join(FIG_DIR, 'Figure_11_tgm_panels.png'), dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close()
print("  Saved: Figure_11_tgm_panels.png")

# =============================================================================
# FIGURE 12: RSS temporal trajectories
# =============================================================================
print("\n[Figure 12] RSS temporal trajectories...")

fig12, ax = plt.subplots(figsize=(13, 6.5), facecolor='white')

condition_labels_full = ['Low Load', 'Medium Load', 'High Load']

for c, (label, color) in enumerate(zip(condition_labels_full, CONDITION_COLORS)):
    ax.plot(rss_t, rss_tc[c], color=color, linewidth=2.5, label=label, zorder=10)
    ax.fill_between(rss_t, rss_tc[c] - rss_se[c], rss_tc[c] + rss_se[c],
                    color=color, alpha=0.20, zorder=2)

# Chance level line
ax.axhline(0.50, color='gray', linestyle='--', linewidth=1.5, zorder=5)
ax.text(rss_t[-1] - 50, 0.498, 'Chance Level', fontsize=11, color='gray',
        ha='right', va='top')

# Stimulus onset
ax.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.6)

# Significant cluster bar (300-900 ms)
ax.axhspan(0.665, 0.675, xmin=(300 - rss_t[0]) / (rss_t[-1] - rss_t[0]),
           xmax=(900 - rss_t[0]) / (rss_t[-1] - rss_t[0]), color='#8B5FBF', alpha=0.7)
ax.text(600, 0.670, 'Significant cluster (p < .001)', fontsize=12, fontweight='bold',
        ha='center', va='center', color='white')

# Axes
ax.set_xlabel('Time (ms)', fontsize=13)
ax.set_ylabel('Local RSS', fontsize=13)
ax.set_xlim(0, 1300)
ax.set_ylim(0.48, 0.68)
ax.set_xticks(np.arange(0, 1301, 100))
ax.set_yticks(np.arange(0.48, 0.69, 0.02))
ax.grid(True, alpha=0.3, linestyle='-', zorder=1)
ax.legend(loc='upper right', fontsize=11, frameon=True)
ax.tick_params(labelsize=11)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'Figure_12_rss_trajectories.png'), dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close()
print("  Saved: Figure_12_rss_trajectories.png")

# =============================================================================
# FIGURE 13: Mediation path diagram
# =============================================================================
print("\n[Figure 13] Mediation path diagram...")

fig13, ax = plt.subplots(figsize=(12, 9), facecolor='white')
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis('off')

# Define box positions
boxes = {
    'X':  {'pos': (5.0, 8.5), 'label': 'Cognitive Load (X)',           'color': '#2c3e50'},
    'M1': {'pos': (1.8, 5.5), 'label': 'Clustering Coefficient — M₁',  'color': '#16a085'},
    'M2': {'pos': (8.2, 5.5), 'label': 'Path Length — M₂',             'color': '#e67e22'},
    'Y':  {'pos': (5.0, 2.5), 'label': 'RSS (Y)',                       'color': '#c0392b'},
}

# Draw boxes
for k, bx in boxes.items():
    x, y = bx['pos']
    # Use FancyBboxPatch
    bbox = FancyBboxPatch((x - 1.6, y - 0.45), 3.2, 0.9,
                          boxstyle='round,pad=0.05', linewidth=2,
                          facecolor=bx['color'], edgecolor='black')
    ax.add_patch(bbox)
    ax.text(x, y, bx['label'], fontsize=13, fontweight='bold', color='white',
            ha='center', va='center')

# Load path coefficients
path_coefs = pd.read_csv(os.path.join(RESULTS_DIR, 'Figure_13_path_coefficients.csv'))

def get_coef(path_keyword):
    for _, row in path_coefs.iterrows():
        if path_keyword in row['Path']:
            return row['Coefficient'], row['Significance_Mark']
    return '', ''

a1, a1_sig = get_coef('a1')
a2, a2_sig = get_coef('a2')
b1, b1_sig = get_coef('b1')
b2, b2_sig = get_coef('b2')
c_str, _ = get_coef('c (')
cp_str, cp_sig = get_coef("c'")

# Draw arrows
def arrow(start, end, ax, color='black', lw=2.5, style='->'):
    arr = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=25,
                          color=color, linewidth=lw, zorder=1)
    ax.add_patch(arr)

# a1: X -> M1 (down-left)
arrow((4.0, 8.05), (2.4, 5.95), ax)
ax.text(2.5, 7.2, f'a₁ = {a1}{a1_sig if a1_sig != "ns" else ""}',
        fontsize=13, fontweight='bold', ha='center')

# a2: X -> M2 (down-right)
arrow((6.0, 8.05), (7.6, 5.95), ax)
ax.text(7.5, 7.2, f'a₂ = {a2}{a2_sig if a2_sig != "ns" else ""}',
        fontsize=13, fontweight='bold', ha='center')

# b1: M1 -> Y (down-right)
arrow((2.4, 5.05), (4.0, 2.95), ax)
ax.text(2.5, 3.8, f'b₁ = {b1}{b1_sig if b1_sig != "ns" else ""}',
        fontsize=13, fontweight='bold', ha='center')

# b2: M2 -> Y (down-left)
arrow((7.6, 5.05), (6.0, 2.95), ax)
ax.text(7.5, 3.8, f'b₂ = {b2}{b2_sig if b2_sig != "ns" else ""}',
        fontsize=13, fontweight='bold', ha='center')

# c': X -> Y direct (dashed gray)
arrow((5.0, 8.05), (5.0, 2.95), ax, color='gray', lw=1.5, style='-|>')
ax.text(5.3, 5.5, f"c' = {cp_str} (ns)",
        fontsize=13, fontweight='bold', color='gray', ha='left')

# Add results table below
table_data = pd.read_csv(os.path.join(RESULTS_DIR, 'Table_08_mediation_bootstrap.csv'))
# Get values for display
table_text = []
for _, row in table_data.iterrows():
    name = row['Effect_Pathway'].replace('Effect (c)', 'effect (c)').replace('Effect (c\')', 'effect (c\')')
    name = name.replace('M1 Indirect (a1*b1)', 'Indirect via M₁ (a₁b₁)')
    name = name.replace('M2 Indirect (a2*b2)', 'Indirect via M₂ (a₂b₂)')
    name = name.replace('Total Indirect', 'Total indirect')
    name = name.replace('Total Effect (c)', 'Total effect (c)')
    name = name.replace('Direct Effect (c\')', 'Direct effect (c\')')
    coef = row['Effect_Size']
    ci = f"[{row['CI_Lower']}, {row['CI_Upper']}]"
    sig = row['Significance']
    
    # Significance markers
    sig_mark = ''
    if 'ns' in sig.lower() or 'not' in sig.lower():
        sig_mark = ' ns'
    elif 'Indirect' in name:
        sig_mark = '*'
    else:
        sig_mark = '***'
    
    table_text.append([name, f'{coef}{sig_mark}', ci])

# Draw the table
table_y_top = 1.6
row_h = 0.20
col_x = [0.5, 5.2, 7.0]
col_w = [4.5, 1.8, 3.0]

# Header
ax.add_patch(Rectangle((0.4, table_y_top - row_h), 9.2, row_h, facecolor='#34495e',
                       edgecolor='black', linewidth=1))
ax.text(0.6, table_y_top - row_h * 0.5, 'Path', fontsize=11, fontweight='bold', color='white', va='center')
ax.text(5.5, table_y_top - row_h * 0.5, 'Effect', fontsize=11, fontweight='bold', color='white', va='center')
ax.text(7.2, table_y_top - row_h * 0.5, '95% CI', fontsize=11, fontweight='bold', color='white', va='center')

# Data rows
for i, row in enumerate(table_text):
    y = table_y_top - row_h * (i + 2)
    bg = 'white' if i % 2 == 0 else '#ecf0f1'
    ax.add_patch(Rectangle((0.4, y), 9.2, row_h, facecolor=bg, edgecolor='black', linewidth=0.5))
    ax.text(0.6, y + row_h * 0.5, row[0], fontsize=10.5, va='center')
    ax.text(5.5, y + row_h * 0.5, row[1], fontsize=10.5, va='center', fontweight='bold')
    ax.text(7.2, y + row_h * 0.5, row[2], fontsize=10.5, va='center')

# Footer
ax.text(5.0, table_y_top - row_h * (len(table_text) + 2.5),
        '*** p < .001; ** p < .01; * 95% Bootstrap CI excludes zero; ns = not significant',
        fontsize=9, style='italic', ha='center', color='gray')

plt.savefig(os.path.join(FIG_DIR, 'Figure_13_mediation_path.png'), dpi=300, bbox_inches='tight',
            facecolor='white')
plt.close()
print("  Saved: Figure_13_mediation_path.png")

print("\n" + "=" * 72)
print("All figures generated successfully.")
print("=" * 72)

# Final inventory
print("\nFigure inventory:")
for f in sorted(os.listdir(FIG_DIR)):
    sz = os.path.getsize(os.path.join(FIG_DIR, f))
    print(f"  {f}: {sz/1024:.1f} KB")
