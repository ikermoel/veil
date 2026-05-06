"""Generate VEIL project figures for README/paper."""
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path('/Users/ikerm/Desktop/VEIL')
RESULTS = ROOT / 'results'
FIGS = ROOT / 'figures'
FIGS.mkdir(exist_ok=True)


def parse_log(log_path, patterns):
    """Parse a log with a step counter + arbitrary loss patterns.

    patterns: dict {key: regex_pattern_with_one_group}
    Returns: dict {key: list of values}, plus 'step' list.
    """
    out = {'step': []}
    for k in patterns:
        out[k] = []

    step_re = re.compile(r'step (\d+)/\d+')
    pat_re = {k: re.compile(p) for k, p in patterns.items()}

    if not log_path.exists():
        return out

    with open(log_path) as f:
        for line in f:
            ms = step_re.search(line)
            if not ms:
                continue
            row = {}
            ok = True
            for k, p in pat_re.items():
                m = p.search(line)
                if m is None:
                    ok = False
                    break
                row[k] = float(m.group(1))
            if ok:
                out['step'].append(int(ms.group(1)))
                for k, v in row.items():
                    out[k].append(v)
    return out


def smooth(arr, window=10):
    arr = np.array(arr)
    if len(arr) <= window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode='valid')


def fig1_evolution_of_attempts():
    """Two panels:
       Left: pixel-MSE loss curve (collapses to a low value but produces blob output).
       Right: diffusion N=1 CE accuracy curve (the only approach that learns)."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    # Left: pixel-only training loss
    pix = parse_log(RESULTS / 'phase2_pixel.log',
                    {'loss': r'loss ([\d.]+)'})
    if pix['step']:
        s = np.array(pix['step'])
        l = np.array(pix['loss'])
        # Take points where step counter is increasing (first config)
        first_run = []
        for i in range(len(s)):
            if i == 0 or s[i] > s[i - 1]:
                first_run.append(i)
            else:
                break
        s_first = s[first_run]
        l_first = l[first_run]
        ax[0].plot(s_first, l_first, color='#888', linewidth=2, label='veil_n5_nocnn (pixel MSE)')
    ax[0].set_xlabel('Training step')
    ax[0].set_ylabel('Pixel MSE loss')
    ax[0].set_title('Pixel MSE: collapses fast to low value\nbut output is a uniform blob')
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    # Right: diffusion CE accuracy — N=1 (the only saved log locally)
    diff_n1 = parse_log(RESULTS / 'diffusion_n1.log',
                        {'ce': r'ce ([\d.]+)', 'acc': r'\(acc ([\d.]+)\)'})

    if diff_n1['step']:
        s1 = np.array(diff_n1['step'])
        a1_raw = np.array(diff_n1['acc'])
        a1 = smooth(a1_raw, window=20)
        ax[1].plot(s1[19:19 + len(a1)], a1, color='#2ca02c',
                   linewidth=2, label='Diffusion N=1 K=5 (no parallel)')
        # Also overlay raw points lightly
        ax[1].scatter(s1, a1_raw, color='#2ca02c', s=3, alpha=0.15)

    # Annotate the N=10 plateau as a horizontal reference (we only have the final number,
    # not the curve, since that log was lost when the droplet was destroyed)
    ax[1].axhline(y=0.189, color='#d62728', linestyle='-', linewidth=2, alpha=0.5,
                  label='Diffusion N=10 K=4 (final = 0.189)')
    ax[1].axhline(y=1/128, color='gray', linestyle='--', linewidth=1, label='Random (1/128)')
    ax[1].set_xlabel('Training step')
    ax[1].set_ylabel('Internal CE accuracy')
    ax[1].set_title('Diffusion + auxiliary CE:\nN=1 reaches ~52%; N=10 plateaus at ~19% (parallel ceiling)')
    ax[1].legend(loc='lower right')
    ax[1].grid(alpha=0.3)
    ax[1].set_ylim(0, 0.7)

    plt.tight_layout()
    out = FIGS / 'fig1_evolution.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'saved {out}')


def fig2_accuracy_comparison():
    """Bar chart of next-char accuracy across all approaches we tried."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    approaches = [
        'Pixel MSE\n(any N)',
        'Pixel CE\n(Image-GPT)',
        'Class\nweighted',
        'Inverted\nrender',
        'Perceptual\nVGG',
        'OCR loss\nN=5',
        'OCR loss\nN=1',
        'Diffusion\nN=10',
        'Diffusion\nN=1',
        'GPT char\n(estimate)',
    ]
    accuracies = [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.125, 0.189, 0.516, 0.65]
    colors = ['#888', '#888', '#888', '#888', '#888', '#888', '#888',
              '#d62728', '#2ca02c', '#1f77b4']

    bars = ax.bar(approaches, accuracies, color=colors, edgecolor='black', linewidth=0.5)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{acc:.2f}', ha='center', va='bottom', fontsize=10)
    ax.axhline(y=1/128, color='gray', linestyle='--', linewidth=1)
    ax.text(len(approaches) - 0.5, 1/128 + 0.01, 'Random (1/128)',
            ha='right', va='bottom', fontsize=9, color='gray')
    ax.set_ylabel('Next-character accuracy')
    ax.set_title('VEIL: accuracy by approach (10M params, ~30 min training)')
    ax.set_ylim(0, 0.75)
    ax.grid(alpha=0.3, axis='y')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    out = FIGS / 'fig2_accuracy.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'saved {out}')


def fig3_pareto_summary():
    """Speed-vs-quality summary."""
    fig, ax = plt.subplots(figsize=(9, 6))

    points = [
        ('GPT char (1×, baseline)', 1.0, 0.65, '#1f77b4', 'o'),
        ('Parallel decoding N=4', 4.0, 0.05, '#888', 's'),
        ('Parallel decoding N=10', 10.0, 0.05, '#888', 's'),
        ('Parallel decoding N=20', 20.0, 0.05, '#888', 's'),
        ('VEIL pixel (any N)', 5.0, 0.05, '#d62728', 'X'),
        ('Diffusion VEIL N=1 K=5', 0.2, 0.516, '#2ca02c', '^'),
        ('Diffusion VEIL N=10 K=4', 2.5, 0.189, '#ff7f0e', '^'),
    ]
    for label, speedup, acc, color, marker in points:
        ax.scatter(speedup, acc, s=200, c=color, marker=marker, edgecolor='black',
                   linewidth=0.8, label=label)
    ax.set_xscale('log')
    ax.set_xlabel('Theoretical speedup vs char GPT (log scale)')
    ax.set_ylabel('Next-char accuracy')
    ax.set_title('Pareto frontier: VEIL does not dominate any point')
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.3)
    ax.axhline(y=1/128, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.set_ylim(0, 0.75)
    plt.tight_layout()
    out = FIGS / 'fig3_pareto.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'saved {out}')


def fig4_sample_grid():
    """Side-by-side sample grid showing approach evolution."""
    from PIL import Image

    samples = [
        ('samples/veil_10m_n20.png', 'Pixel MSE N=20\n(mode collapse: same\n"ã" repeated)'),
        ('samples/veil_10m_n5_imagegpt.png', 'Image-GPT pixel CE\n(white blob)'),
        ('samples/smoke_weighted_n5.png', 'Class weighting=50\n(repeated bands)'),
        ('samples/veil_10m_n5_inverted.png', 'Inverted render\n(identical boxes)'),
        ('samples/char_pretrain_n5_step00002500.png', 'Supervised pretrain\n(LEGIBLE)'),
        ('samples/diffusion_veil_n10_step00002500.png', 'Diffusion N=10\n(letters but wrong\ncontent)'),
    ]

    fig, axes = plt.subplots(1, len(samples), figsize=(20, 5))
    for ax, (path, title) in zip(axes, samples):
        full = ROOT / path
        if full.exists():
            img = Image.open(full).convert('L')
            ax.imshow(img, cmap='gray', aspect='auto')
        else:
            ax.text(0.5, 0.5, f'(missing:\n{Path(path).name})', ha='center', va='center',
                    transform=ax.transAxes)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    plt.tight_layout()
    out = FIGS / 'fig4_samples.png'
    plt.savefig(out, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'saved {out}')


if __name__ == '__main__':
    fig1_evolution_of_attempts()
    fig2_accuracy_comparison()
    fig3_pareto_summary()
    fig4_sample_grid()
    print('\nAll figures generated in', FIGS)
