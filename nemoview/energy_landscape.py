"""Publication renderer: transition-derived energies, separate spin columns."""
from io import BytesIO
import threading
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib import rc_context
from nemoview.dashboard_core import _format_rate_components, relaxation_targets, visible_rates

_LOCK = threading.RLock()


def _arrow_curvature(ax, start, finish, preferred, levels, centers, half, source, target, label_boxes=()):
    """Choose a bend in display coordinates that clears bars and labels."""
    isc = source.startswith("S") and target.startswith("T")
    downhill_relaxation = bool(label_boxes) and source[0] == target[0] and finish[1] <= start[1]
    use_preferred_lane = isc or downhill_relaxation
    obstacles = []
    padding = 5 * ax.figure.dpi / 72
    for state, energies in levels.items():
        if state in (source, target):
            continue
        corners = ax.transData.transform([
            (centers[state] - half, min(energies)),
            (centers[state] + half, max(energies))])
        obstacles.append((corners[0] - padding, corners[1] + padding))
    if not obstacles and not label_boxes and not use_preferred_lane:
        return preferred
    a, b = ax.transData.transform([start, finish])
    midpoint = (a + b) / 2
    delta = b - a
    t = np.linspace(0, 1, 321)[:, None]
    best, best_score = preferred, None
    factors = (1., .75, .5, .25, 0., 1.5, 2., -.25, -.5, -.75, -1., -1.5, -2.)
    if label_boxes:
        factors += (2.5, -2.5, 3., -3., 4., -4.)
    if use_preferred_lane:
        # A long relaxation can need a deeper bend to get under an
        # intervening state label. Try that before moving above the bars.
        magnitudes = (.025, .05, .10, .15, .20, .25, .30, .35, .40, .45, .50,
                      .55, .60, .65, .70, .75, .80, .90, 1., 1.15, 1.30, 1.50)
        radii = [preferred, 0.] + [sign * radius for sign in (-1, 1) for radius in magnitudes]
    else:
        radii = [preferred * factor for factor in factors]
    for radius in radii:
        control = midpoint + radius * np.array([delta[1], -delta[0]])
        points = (1-t)**2 * a + 2*(1-t)*t * control + t**2 * b
        hits = sum(np.any(np.all((points >= low) & (points <= high), axis=1))
                   for low, high in obstacles)
        label_hits = sum(np.any(np.all((points >= low) & (points <= high), axis=1))
                         for low, high in label_boxes)
        distance = abs(radius - preferred)
        if use_preferred_lane:
            x0, y0, x1, y1 = ax.bbox.extents
            outside = np.any((points[:, 0] < x0) | (points[:, 0] > x1) |
                             (points[:, 1] < y0) | (points[:, 1] > y1))
            side_cost = 0 if radius * preferred > 0 else (1 if radius == 0 else 2)
            score = (outside, label_hits, hits, side_cost, distance)
        else:
            score = (label_hits, hits, radius * preferred < 0, distance)
        if best_score is None or score < best_score:
            best, best_score = radius, score
    return best


def render_energy_landscape(rates, cutoff=5, labels=False, output_format="png", mode="Dark", figsize=None):
    if mode not in ("Light", "Dark"):
        raise ValueError("Diagram mode must be Light or Dark.")
    if output_format not in ("png", "pdf"):
        raise ValueError("Diagram export must be PNG or PDF.")
    dark = mode == "Dark"
    background, ink, muted = ("#101b2b", "#e7eef8", "#9fadc1") if dark else ("#ffffff", "#172b42", "#66788c")
    colors = {"S": "#79b5ff" if dark else "#24558b", "T": "#ecd563" if dark else "#b99816"}
    levels, edges = {}, []
    shown = visible_rates(rates, cutoff)
    initials = rates.Transition.str.extract(r"^([ST]\d+)")[0]
    relaxations = relaxation_targets(rates)
    for state, table in rates.groupby(initials, sort=True):
        ground = table.loc[table.Transition == state + "->S0"]
        if ground.empty:
            continue
        base = float(ground.iloc[0]["AvgDE+L"])
        if not np.isfinite(base):
            continue
        levels.setdefault(state, []).append(base)
        for _, row in table.iterrows():
            # Prob contains corrected integrated yields for ground-state
            # channels; recycling must not hide low-branching final decay.
            if row.name not in shown.index:
                continue
            target = row.Transition.split(">")[-1]
            end = 0. if target == "S0" else base + float(row["AvgDE+L"])
            if not np.isfinite(end):
                continue
            if target != "S0":
                levels.setdefault(target, []).append(end)
            edges.append((state, target, base, end, row))
    if not levels:
        raise ValueError("No finite transition-derived energy levels to display.")
    spins = {spin: sorted((s for s in levels if s[0] == spin), key=lambda s: int(s[1:]),
                          reverse=spin == "S") for spin in "ST"}
    # Equal-width lanes. Higher states expand their spin column instead of colliding.
    centers = {}
    cursor = 0.
    for spin in "ST":
        for state in spins[spin]:
            centers[state] = cursor
            cursor += 1.35
        cursor += .7
    half = .43
    all_y = [0.] + [v for values in levels.values() for v in values]
    low, high = min(all_y), max(all_y)
    span = max(high-low, .5)
    # A fixed 89 mm canvas preserves readable type at single-column size.
    # Compress the physical height, not the energy scale: all y positions
    # remain linear in eV, including the shared S0 baseline.
    width = 3.5
    legend_rows = len(edges) if labels else 0
    legend_height = .17 * legend_rows + (.08 if legend_rows else 0.)
    plot_height = max(1.5, .19 * max(sum(len(set(round(v, 6) for v in levels[state])) for state in spins[spin]) for spin in "ST") + .65)
    height = plot_height + legend_height
    if figsize is not None:
        width, height = map(float, figsize)
        if not (np.isfinite([width, height]).all() and 3.5 <= width <= 10 and 1.5 <= height <= 10):
            raise ValueError("Diagram size must be 3.5–10 inches wide and 1.5–10 inches high.")
        height = max(height, legend_height + 1.5)
        plot_height = height - legend_height
    with _LOCK, rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                            "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = Figure(figsize=(width, height), facecolor=background)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([.16, (legend_height+.10)/height, .68, (plot_height-.20)/height])
        ax.set_facecolor(background)
        ax.axis("off")
        ax.set_xlim(-1., max(centers.values())+1.)
        ax.set_ylim(low-.20*span, high+.30*span)
        ax.text(-.17, .5, "Energy (eV)", transform=ax.transAxes, rotation=90,
                color=ink, fontsize=8, ha="center", va="center")
        state_texts = []
        for state, center in centers.items():
            values = sorted(set(round(v, 6) for v in levels[state]))
            color = colors[state[0]]
            if len(values) > 1:
                ax.fill_between([center-half, center+half], values[0], values[-1], color=color, alpha=.10, linewidth=0)
            for energy in values:
                ax.plot([center-half, center+half], [energy]*2, color=color, lw=2.5, solid_capstyle="butt", zorder=4)
            state_texts.append(ax.text(center, values[0]-.065*span, f"{state[0]}$_{{{state[1:]}}}$",
                    ha="center", va="top", color=ink, fontsize=10))
        # Convert the actual 2.5 pt stroke thickness to energy units. Labels
        # coalesce only within a state; raw levels and transition energies stay
        # unchanged. Resizing can resolve previously overlapping labels.
        bar_tolerance = (2.5/72) / (plot_height-.20) * np.ptp(ax.get_ylim())
        # Group bars by vertical overlap on each label side, including
        # different state lanes. Anchor each group to one reported member.
        for spin in "ST":
            entries = sorted((energy, centers[state]) for state in spins[spin]
                             for energy in sorted(set(levels[state])))
            if not entries:
                continue
            groups = []
            for entry in entries:
                energy = entry[0]
                if groups and (energy-groups[-1][0][0] <= bar_tolerance or
                               f"{energy:.2f}" == f"{groups[-1][-1][0]:.2f}"):
                    groups[-1].append(entry)
                else:
                    groups.append([entry])
            values = [np.mean([energy for energy, _ in group]) for group in groups]
            labels_here = [f"{min(group, key=lambda e: abs(e[0]-value))[0]:.2f}"
                           for group,value in zip(groups,values)]
            positions = np.array(values, dtype=float)
            for i in range(1, len(positions)):
                positions[i] = max(positions[i], positions[i-1]+(10/72)/(plot_height-.20)*np.ptp(ax.get_ylim()))
            positions -= (positions.mean()-np.mean(values))
            left = spin == "S"
            side = -1 if left else 1
            outer = min(centers.values())-half if left else max(centers.values())+half
            xtext = outer+side*.18
            for (label, group), ytext in zip(zip(labels_here, groups), positions):
                for energy, center in group:
                    xline = center+side*half
                    ax.plot([xline, outer+side*.045, xtext-side*.025], [energy, energy, ytext],
                            color=muted, lw=.6, alpha=.60, zorder=1)
                ax.text(xtext, ytext, label, ha="right" if left else "left",
                        va="center", color=ink, fontsize=8.5)
        # A single shared ground-state baseline anchors the composition.
        ax.plot([min(centers.values())-half, max(centers.values())+half], [0, 0], color=muted, lw=1.4)
        ax.text(np.mean(list(centers.values())), -.085*span, "S$_0$", ha="center", va="top", color=ink, fontsize=10)
        # Include the actual typographic extents when routing ISC and relaxation.
        renderer = fig.canvas.get_renderer()
        pad = 3.0 * fig.dpi / 72
        label_boxes = []
        for artist in state_texts:
            bbox = artist.get_window_extent(renderer)
            label_boxes.append((np.array([bbox.x0-pad, bbox.y0-pad]),
                                np.array([bbox.x1+pad, bbox.y1+pad])))
        handles, legend_text = [], []
        for index, (state, target, base, end, row) in enumerate(edges):
            color = colors[state[0]]
            radiative = "->" in row.Transition
            if target == "S0":
                x = centers[state] + (-.34 if radiative else .34)
                start, finish, curvature = (x, base), (x, 0), 0
            else:
                # Cross-spin endpoints depend on originating spin: S right→left,
                # T left→right. Mirrored state order keeps both paths separated.
                direction = (1 if state[0] == "S" else -1) if state[0] != target[0] else (
                    1 if centers[target] > centers[state] else -1)
                start = (centers[state]+direction*half, base)
                finish = (centers[target]-direction*half, end)
                # Upward concavity for uphill transitions, downward concavity
                # for downhill transitions, independent of horizontal direction.
                # Compare the displayed state levels: transition-derived endpoints
                # can differ between forward and reverse ensemble averages.
                uphill = min(levels[target]) > min(levels[state])
                curvature = (.25 if uphill else -.25) * direction
                isc = state.startswith("S") and target.startswith("T")
                if isc:
                    # Arc3's sign is relative to the direction of travel.
                    # Put ISC above the levels, independent of the energy gap.
                    curvature = -.25 * direction
                curvature = _arrow_curvature(ax, start, finish, curvature,
                                             levels, centers, half, state, target,
                                             label_boxes if isc else ())
            arrow = FancyArrowPatch(start, finish, connectionstyle=f"arc3,rad={curvature}",
                arrowstyle="-|>", mutation_scale=10, linewidth=1.6,
                linestyle="solid" if radiative or target != "S0" else (0, (3, 2)),
                color=color, shrinkA=2, shrinkB=2, zorder=5, clip_on=False)
            ax.add_patch(arrow)
            if labels:
                handles.append(Line2D([0], [0], color=color, lw=1.6))
                mantissa, error, exponent = _format_rate_components(float(row.Rate), float(row.Error))
                rate_label = rf"$({mantissa}\pm{error})\times10^{{{exponent}}}\;\mathrm{{s}}^{{-1}}$"
                legend_text.append(row.Transition.replace("~>", " ⇝ ").replace("->", " → ")
                                   + ": " + rate_label)
        if labels and handles:
            ax.legend(handles, legend_text, loc="lower center", bbox_to_anchor=(.5, .02/height), bbox_transform=fig.transFigure,
                       frameon=False, ncol=1, fontsize=8, labelcolor=ink,
                       handlelength=1.8, borderaxespad=0., labelspacing=.30)
        # Show the assumed pathways explicitly without inventing finite rates.
        for source, target in relaxations.items():
            if source not in centers or target not in centers:
                continue
            direction = 1 if centers[target] > centers[source] else -1
            start = (centers[source]+direction*half, min(levels[source]))
            end = (centers[target]-direction*half, min(levels[target]))
            # Downhill dotted paths start with a shallow bend below the
            # levels. The router can deepen it for intervening labels.
            curvature = .10 * direction if end[1] <= start[1] else .15 * direction
            curvature = _arrow_curvature(ax, start, end, curvature,
                                         levels, centers, half, source, target, label_boxes)
            ax.add_patch(FancyArrowPatch(start, end, connectionstyle=f"arc3,rad={curvature}",
                arrowstyle="-|>", mutation_scale=9, linewidth=1.4, linestyle=":",
                color=colors[source[0]], shrinkA=2, shrinkB=2, clip_on=False, zorder=5))
        output = BytesIO()
        fig.savefig(output, format=output_format, dpi=min(600, 3200/max(width, height)), facecolor=background,
                    bbox_inches=None)
        fig.clear()
        # Release the high-resolution Agg buffer before another theme/export.
        fig.set_canvas(None)
        return output.getvalue()
