import numpy as np
import matplotlib.pyplot as plt
import seaborn   # registers the 'mako' colormap
from matplotlib.colors import ListedColormap as ColorList

EXIT_TIME_CMAP = ColorList(plt.get_cmap('mako')(np.linspace(0.0, 0.85, 256)))  # mako without its near-white end
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap
from LOPAX.parameters import CERT_LIMIT

# ----------------------------------------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------------------------------------


def plot_grid(cabin, paths, seats, exit_time):
    """Plot the cabin grid with passenger paths colored by exit time (index space, for checking the grid)."""
    # cell types -> 4 colors: blocked, seat, floor, exit
    grid  = cabin['grid']
    codes = {'#': 0, 'S': 1, 's': 1, '-': 1, 'A': 2, '.': 2, 'P': 2, 'X': 3}
    image = np.vectorize(codes.get)(grid)
    cmap  = ListedColormap(['dimgray', 'lightsteelblue', 'white', 'limegreen'])

    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(image, cmap=cmap, vmin=0, vmax=3)

    # one line per passenger from seat (dot) to exit
    norm   = plt.Normalize(exit_time.min(), exit_time.max())
    colors = plt.cm.viridis(norm(exit_time))
    for seat, color in zip(seats, colors):
        p = np.array(paths[seat][0])
        ax.plot(p[:, 1], p[:, 0], '-', color=color, alpha=0.4, lw=1.5)
        ax.plot(p[0, 1], p[0, 0], 'o', color=color, ms=4)
    for name, (i, j) in cabin['exits'].items():
        ax.text(j, i, name, fontsize=7, ha='center', va='center')

    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax, label='exit time [s]')
    ax.set_xlabel('column (lateral)')
    ax.set_ylabel('row (nose -> tail)')
    fig.tight_layout()
    return fig


def plot_monte_carlo(results, cabin, map_scenario='Certification'):
    """Plot the TET spread and evacuation progress of each scenario, and the per-seat mean exit time of one scenario."""
    colors = ['#2a78d6', '#eb6834']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={'width_ratios': [1, 1, 0.7]})

    t_end  = max(CERT_LIMIT, max(times.max() for _, _, times in results.values())) * 1.05
    bins   = np.linspace(0, t_end, 60)
    t_grid = np.linspace(0, t_end, 400)
    for (name, (seats, _, times)), color in zip(results.items(), colors):
        # left: histogram of TET over runs
        total = times.max(axis=1)
        axes[0].hist(total, bins=bins, color=color, alpha=0.35)
        axes[0].hist(total, bins=bins, color=color, histtype='step', lw=2, label=name)

        # middle: passengers out against time, median and 5-95 % band
        evacuated = (times[:, :, None] <= t_grid).sum(axis=1)
        p5, p50, p95 = np.percentile(evacuated, [5, 50, 95], axis=0)
        axes[1].fill_between(t_grid, p5, p95, color=color, alpha=0.2, lw=0)
        axes[1].plot(t_grid, p50, color=color, lw=2, label=f'{name} (median, 5-95% band)')

    for ax in axes[:2]:
        ax.axvline(CERT_LIMIT, color='0.3', ls='--', lw=1)
        ax.set_xlim(0, t_end)
        ax.set_xlabel('time [s]')
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, loc='upper left')
    axes[0].text(CERT_LIMIT, axes[0].get_ylim()[1] * 0.95, ' 90 s limit', color='0.3', va='top')
    axes[0].set_ylabel('Monte Carlo runs')
    axes[1].set_ylabel('passengers evacuated')

    # right: mean exit time of every seat
    seats, _, times = results[map_scenario]
    mean_map = np.full(cabin['grid'].shape, np.nan)
    for k, seat in enumerate(seats):
        mean_map[seat] = times[:, k].mean()
    im = axes[2].imshow(mean_map, cmap='Blues')
    fig.colorbar(im, ax=axes[2], label='mean exit time [s]')
    axes[2].set_xlabel('column (lateral)')
    axes[2].set_ylabel('row (nose -> tail)')
    fig.tight_layout()
    return fig


def plot_lopa_paths(lopa, cabin, paths, seats, exit_time, blocked, save_path):
    """Draw the RCAIDE LOPA to scale with evacuation paths colored by exit time; saves an html file at save_path."""
    fig   = go.Figure()

    # cabin objects to scale
    fills = {'seat': 'lightskyblue', 'galley': 'sandybrown', 'door': 'whitesmoke'}
    for obj in lopa:
        kind = 'seat' if obj[10] else 'galley' if obj[12] else 'door'
        fig.add_shape(type='rect', x0=obj[2] - obj[5] / 2, x1=obj[2] + obj[5] / 2, y0=obj[3] - obj[6] / 2, y1=obj[3] + obj[6] / 2,
                      line=dict(color='steelblue', width=1), fillcolor=fills[kind])

    # one path per passenger at the physical cell positions
    norm = plt.Normalize(exit_time.min(), exit_time.max())
    for seat, t in zip(seats, exit_time):
        cells = paths[seat][0]
        r, g, b, _ = plt.cm.viridis(norm(t))
        fig.add_trace(go.Scatter(x=[cabin['x'][i] for i, _ in cells], y=[cabin['y'][j] for _, j in cells], mode='lines',
                                 line=dict(color=f'rgb({255 * r:.0f},{255 * g:.0f},{255 * b:.0f})', width=2),
                                 opacity=0.6, hovertext=f'seat {seat}: {t:.1f} s', hoverinfo='text', showlegend=False))

    # open exits green squares, blocked exits red crosses
    for name, (i, j) in {**cabin['exits'], **blocked}.items():
        is_open = name in cabin['exits']
        fig.add_trace(go.Scatter(x=[cabin['x'][i]], y=[cabin['y'][j]], mode='markers+text', text=[name], textposition='middle right',
                                 marker=dict(symbol='square' if is_open else 'x', size=12, color='limegreen' if is_open else 'crimson'),
                                 showlegend=False))

    fig.update_yaxes(scaleanchor='x', scaleratio=1)
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white', font=dict(family='Times New Roman'))
    fig.write_html(save_path)
    return fig


def plot_style():
    """Figure style shared by the paper figures: Times New Roman, 16 pt labels."""
    plt.rcParams['axes.linewidth'] = 1.
    plt.rcParams['font.family']    = 'Times New Roman'
    plt.rcParams.update({'axes.labelsize': 16, 'xtick.labelsize': 16, 'ytick.labelsize': 16, 'axes.titlesize': 16})
    return


def plot_cabin_floor(ax, layout, cabin, paths, seats, exit_time, blocked, norm, cmap=EXIT_TIME_CMAP):
    """Draw one cabin floor to scale (nose left): LOPA objects, evacuation paths colored by exit time, and the exits."""
    lopa = np.asarray(layout.object_coordinates)

    # seats, galleys and door rows from the LOPA
    fills = {'seat': '0.9', 'galley': '0.6', 'door': 'white'}
    for obj in lopa:
        kind = 'seat' if obj[10] else 'galley' if obj[12] else 'door'
        ax.add_patch(plt.Rectangle((obj[2] - obj[5] / 2, obj[3] - obj[6] / 2), obj[5], obj[6],
                                   facecolor=fills[kind], edgecolor='0.7', lw=0.3))

    # one path per passenger at the physical cell positions
    colors = cmap(norm(exit_time))
    for seat, color in zip(seats, colors):
        cells = paths[seat][0]
        ax.plot([cabin['x'][i] for i, _ in cells], [cabin['y'][j] for _, j in cells], color=color, lw=2.5, alpha=0.8)

    # open exits as squares, blocked exits as crosses
    for name, (i, j) in {**cabin['exits'], **blocked}.items():
        is_open = name in cabin['exits']
        ax.plot(cabin['x'][i], cabin['y'][j], 's' if is_open else 'X', color='tab:green' if is_open else 'tab:red', ms=8, mec='k', mew=0.5)

    # one type label per exit station below the cabin, merging adjacent pairs of the same type
    all_exits = {**cabin['exits'], **blocked}
    stations  = sorted({(cabin['x'][i], cabin['exit_types'][n]) for n, (i, j) in all_exits.items()})
    groups    = []
    for x, e_type in stations:
        if groups and groups[-1][1] == e_type and x - groups[-1][0][-1] < 1.5:
            groups[-1][0].append(x)
        else:
            groups.append(([x], e_type))
    y_label = min(cabin['y']) - 0.6
    for xs, e_type in groups:
        label = e_type.replace('_', ' ') if len(xs) == 1 else f"{len(xs)} x {e_type.replace('_', ' ')}"
        ax.text(np.mean(xs), y_label, label, ha='center', va='top', fontsize=12)

    ax.set_aspect('equal')
    ax.set_ylim(y_label - 1.2, max(cabin['y']) + 0.6)
    return
