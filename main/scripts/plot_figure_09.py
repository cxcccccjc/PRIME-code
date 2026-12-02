"""Plot field reconstruction over privacy conditions and withholding rates."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
METHODS = ['PRIME-before', 'PRIME-after', 'DMF', 'DMF-after',
           'DP-DMF', 'SGD-DMF', 'FLAMF-PA', 'Iterative-LDP']
LABELS = ['PRIME (w/o RVR)', 'PRIME (w/ RVR)',
          'DMF (nonprivate, w/o RVR)', 'DMF (nonprivate, w/ RVR)',
          'DP-DMF', 'SGD-DMF (nonprivate)', 'FLAMF-PA', 'Iterative LDP']
COLORS = ['#73335C', '#73335C', '#252936', '#252936',
          '#247C8A', '#5C68A6', '#C28B18', '#AD5E32']
MARKS = ['s', 'o', 'D', 'v', '^', 'x', 'P', '*']
STYLES = ['--', '-', ':', '-', '-.', '--', ':', '-.']
EPS = np.arange(2, 9)
WIDTH = 7.139671076795127
HEIGHT = 3.70


def add_inset(ax, curves):
    """Retain the original data-aware inset rule and all plotted coordinates."""
    focus = ['PRIME-before', 'FLAMF-PA', 'Iterative-LDP']
    low = min(curves[m].min() for m in focus)
    high = max(curves[m].max() for m in focus)
    ylim = ax.get_ylim()
    if high - low >= .45 * (ylim[1] - ylim[0]):
        return False
    boxes = [(x, y, width, height)
             for width in [.56, .48, .42, .36, .32]
             for height in [.34, .30, .26]
             for x in [.12, .20, .36] if x + width <= .96
             for y in np.arange(.30, .65, .02) if y + height <= .93]
    points = []
    for values in curves.values():
        x = np.linspace(2, 8, 121)
        y = np.interp(x, EPS, values)
        points.extend(np.column_stack(((x - 1.8) / 6.4,
                                      (y - ylim[0]) / (ylim[1] - ylim[0]))))
    points = np.asarray(points)
    def occupancy(box):
        x, y, width, height = box
        return ((points[:, 0] > x - .04) &
                (points[:, 0] < x + width + .025) &
                (points[:, 1] > y - .015) &
                (points[:, 1] < y + height + .015)).sum()
    empty = [box for box in boxes if occupancy(box) == 0]
    if not empty:
        return False
    ia = ax.inset_axes(max(empty, key=lambda box: box[2] * box[3]))
    for method in focus:
        i = METHODS.index(method)
        ia.plot(EPS, curves[method], color=COLORS[i], ls=STYLES[i],
                marker=MARKS[i], ms=1.7, lw=.75, mfc='white', mew=.5)
    ia.margins(y=.18)
    ia.set_xlim(1.85, 8.15)
    ia.set_xticks([2, 5, 8])
    ia.yaxis.set_major_locator(MaxNLocator(2))
    ia.tick_params(labelsize=5.3, length=1.3, pad=.8)
    ia.tick_params(axis='x', labelbottom=False)
    ia.grid(alpha=.25, ls='--', lw=.3)
    ia.set_facecolor('#FCFCFD')
    ax.indicate_inset_zoom(ia, edgecolor='#747886', alpha=.55, lw=.45)
    return True


def full_comparison(data):
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 6.4,
        'axes.labelsize': 6.6, 'axes.titlesize': 6.7,
        'xtick.labelsize': 6.0, 'ytick.labelsize': 6.0,
        'legend.fontsize': 6.1, 'axes.linewidth': .55,
        'xtick.major.size': 2.3, 'ytick.major.size': 2.3,
        'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6,
        'axes.labelpad': 1.7, 'axes.titlepad': 3,
        'svg.fonttype': 'none', 'pdf.fonttype': 42,
        'savefig.facecolor': 'white'})
    fig, axs = plt.subplots(4, 4, figsize=(WIDTH, HEIGHT))
    insets = 0
    for row, (metric, dataset) in enumerate([
            ('all_rmse', 'TaxiBJ2014'), ('all_rmse', 'METR-LA'),
            ('hidden_rmse', 'TaxiBJ2014'), ('hidden_rmse', 'METR-LA')]):
        for col, missing in enumerate([.05, .10, .20, .40]):
            ax = axs[row, col]
            curves = {}
            for i, method in enumerate(METHODS):
                selected = data[(data.metric == metric) & (data.dataset == dataset) &
                                np.isclose(data.missing, missing) & (data.method == method)]
                selected = selected.sort_values('epsilon_cap')
                assert np.array_equal(selected.epsilon_cap.to_numpy(), EPS)
                values = selected.rmse.to_numpy()
                curves[method] = values
                ax.plot(EPS, values, label=LABELS[i], color=COLORS[i],
                        marker=MARKS[i], ls=STYLES[i], ms=2.5, mew=.65,
                        lw=1.1 if method.startswith('PRIME') else .9,
                        markevery=(i % 2, 2) if method in ['DMF', 'DMF-after'] else 1,
                        mfc=COLORS[i] if method in ['PRIME-after', 'DMF-after'] else 'white',
                        zorder=4 if method.startswith('PRIME') else 2)
            ax.grid(True, ls='--', lw=.38, alpha=.32, color='#9AA3AC')
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(x=.04, y=.10)
            ax.set_xticks(EPS)
            ax.tick_params(axis='x', labelbottom=(row == 3))
            ax.set_xlim(1.8, 8.2)
            name = 'TaxiBJ' if dataset == 'TaxiBJ2014' else 'METR-LA'
            ax.set_title(f'({chr(97 + 4 * row + col)}) {name}, {int(missing * 100)}%')
            if col == 0:
                ax.set_ylabel('RMSE' if dataset == 'TaxiBJ2014' else 'RMSE (mph)')
            if row == 3:
                ax.set_xlabel(r'Privacy condition $\epsilon$')
            if dataset == 'METR-LA':
                insets += add_inset(ax, curves)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    for order, y in [([0, 1, 4, 6, 7], .995), ([2, 3, 5], .963)]:
        fig.legend([handles[i] for i in order], [labels[i] for i in order],
                   loc='upper center', bbox_to_anchor=(.52, y), ncol=len(order),
                   fontsize=6.1, frameon=False, columnspacing=1.2, handlelength=2,
                   handletextpad=.35, borderaxespad=0)
    # Preserve the original panel height while sharing the horizontal labels.
    old_panel_height_pt = 168.0072544762 * (.81 - .15) / (2 + .70 * .90)
    top, bottom = .885, .09
    hspace = (72 * HEIGHT * (top - bottom) / old_panel_height_pt - 4) / 3
    fig.subplots_adjust(left=.055, right=.985, bottom=bottom, top=top,
                        hspace=hspace, wspace=.27)
    # Reclaim the unused left gutter without rescaling any fonts or panel height.
    for _ in range(3):
        fig.canvas.draw()
        left = fig.get_tightbbox(fig.canvas.get_renderer()).x0 * 72
        delta = (left - 1.2) / (72 * WIDTH)
        if delta <= .00005:
            break
        fig.subplots_adjust(left=fig.subplotpars.left - delta)
    return fig


def hidden_cell_overview(data):
    """Two fields, the same six-worker cohort size and 20% withholding."""
    rows = data[(data.metric == 'hidden_rmse') & np.isclose(data.missing, .2)]
    styles = [
        ('PRIME-before', 'PRIME', '#00736f', 'o', '-'),
        ('Iterative-LDP', 'Iterative LDP', '#4d6185', 's', '--'),
        ('FLAMF-PA', 'FLAMF-PA', '#a95822', '^', ':'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), facecolor='white')
    fields = [('TaxiBJ2014', 'TaxiBJ', 'inflow count'), ('METR-LA', 'METR-LA', 'mph')]
    for ax, (dataset, name, unit) in zip(axes, fields):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dee4e8', linewidth=.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#aebbc2')
        for method, label, color, marker, style in styles:
            curve = rows[(rows.dataset == dataset) & (rows.method == method)].sort_values('epsilon_cap')
            ax.plot(curve.epsilon_cap, curve.rmse, label=label, color=color, linestyle=style,
                    marker=marker, markersize=5, linewidth=2, markerfacecolor='white', markeredgewidth=1.3)
            if method == 'PRIME-before':
                value = curve.loc[curve.epsilon_cap == 4, 'rmse'].item()
                ax.annotate(f'{value:.2f}', (4, value), xytext=(7, 6), textcoords='offset points',
                            color=color, fontsize=11, fontweight='bold')
        ax.set_title(name, loc='left', fontsize=15, fontweight='bold')
        ax.set_xlabel('Inference condition', fontsize=11)
        ax.set_ylabel(f'Hidden-cell RMSE ({unit})', fontsize=11)
        ax.set_xticks(EPS)
        ax.margins(x=.05, y=.13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=.083, right=.985, bottom=.265, top=.87, wspace=.31)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('build/figure_09.pdf'))
    parser.add_argument('--preview', type=Path)
    parser.add_argument('--overview', action='store_true', help='Plot hidden cells at 20% withholding')
    args = parser.parse_args()
    data = pd.read_csv(HERE.parent / 'data' / 'figure_09.csv', float_precision='round_trip')
    fig = hidden_cell_overview(data) if args.overview else full_comparison(data)
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180 if args.overview else 'figure', bbox_inches=None)
    if args.preview:
        fig.savefig(args.preview, dpi=220, bbox_inches=None)
    print(target)
    plt.close(fig)


if __name__ == '__main__':
    main()
