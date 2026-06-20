"""Fische — a population-genetics "fish pond" simulation.

Model
-----
* Each fish has ``k`` genes; each gene has 2 alleles (it is diploid).
* Each gene is a locus with exactly **two colors**. Colors carry numbers in
  increasing order, two per gene::

      gene 0 -> colors {1, 2}
      gene 1 -> colors {3, 4}
      gene 2 -> colors {5, 6}
      ...

  A color belongs to exactly one gene.  An allele for gene ``g`` is therefore
  always one of gene ``g``'s two colors.
* The **gene pool** starts with ``chips_per_color`` chips of every color
  (default 25).  Drawing an allele takes a chip *out* of the pool
  (sampling **without replacement**) so the pool genuinely depletes.
* A fish's **size** is the sum of the numbers of its ``2k`` alleles.

One round (generation)
----------------------
1. Compute the size of every fish in the current population (``N`` fish).
2. **Selection:** remove the ``q`` largest fish.
3. **Mating:** count, per color, how often it occurs among the surviving
   alleles and *add* those counts onto the existing gene pool.  (Survivors
   "reproduce" by enriching the pool with their genes.)
4. **Refill** back to ``N`` fish, drawn from the (updated) pool without
   replacement.  Two switchable schemes:

   * ``"overlapping"``  — the ``N - q`` survivors stay alive as individuals and
     only ``q`` brand-new fish are drawn.  (With N=12, q=6 this draws 6 new
     fish — matching the verbal description.  This scheme is pool-neutral:
     +``2k(N-q)`` chips added in mating, -``2k*q`` drawn here.)
   * ``"nonoverlapping"`` — the whole population is replaced: a fresh set of
     ``N`` fish is drawn.  Survivors persist only through the genes they added
     to the pool (classic Wright–Fisher).  This scheme drains the pool by
     ``2k*q`` chips per round and may exhaust it.

Repeat for ``R`` rounds.  If a gene's two colors both run out of chips while
drawing, the simulation stops early and reports it (the pool was exhausted).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class SimConfig:
    """Parameters of one simulation run."""

    N: int = 12               # population size
    q: int = 6                # number of largest fish removed each round
    R: int = 4                # number of rounds (generations)
    k: int = 3                # genes per fish
    chips_per_color: int = 12  # initial chips of every color in the pool
    mode: str = "overlapping"  # "overlapping" or "nonoverlapping"
    seed: int | None = 0      # RNG seed for reproducibility

    @property
    def n_colors(self) -> int:
        return 2 * self.k

    @property
    def colors(self) -> list[int]:
        """Color numbers 1 .. 2k."""
        return list(range(1, self.n_colors + 1))

    def gene_colors(self, gene: int) -> tuple[int, int]:
        """The two color numbers belonging to ``gene`` (0-indexed)."""
        return (2 * gene + 1, 2 * gene + 2)

    def color_gene(self, color: int) -> int:
        """The gene (0-indexed) that ``color`` belongs to."""
        return (color - 1) // 2

    def validate(self) -> None:
        if not (0 <= self.q < self.N):
            raise ValueError("need 0 <= q < N")
        if self.k < 1:
            raise ValueError("need k >= 1")
        if self.mode not in ("overlapping", "nonoverlapping"):
            raise ValueError("mode must be 'overlapping' or 'nonoverlapping'")


# --------------------------------------------------------------------------- #
# Gene pool
# --------------------------------------------------------------------------- #
class GenePool:
    """A finite bag of colored chips, drawn from without replacement."""

    def __init__(self, config: SimConfig):
        self.cfg = config
        # counts[c] = number of chips of color c (1-indexed; index 0 unused)
        self.counts = np.zeros(config.n_colors + 1, dtype=np.int64)
        self.counts[1:] = config.chips_per_color

    # -- queries ----------------------------------------------------------- #
    def total(self) -> int:
        return int(self.counts.sum())

    def snapshot(self) -> np.ndarray:
        """Copy of per-color counts (index 0 unused)."""
        return self.counts.copy()

    def gene_total(self, gene: int) -> int:
        c1, c2 = self.cfg.gene_colors(gene)
        return int(self.counts[c1] + self.counts[c2])

    # -- mutation ---------------------------------------------------------- #
    def draw_allele(self, gene: int, rng: np.random.Generator) -> int:
        """Draw (and remove) one chip for ``gene``, weighted by current counts.

        Returns the drawn color number, or 0 if the gene's chips are exhausted.
        """
        c1, c2 = self.cfg.gene_colors(gene)
        n1, n2 = self.counts[c1], self.counts[c2]
        total = n1 + n2
        if total == 0:
            return 0  # exhausted
        color = c1 if rng.integers(total) < n1 else c2
        self.counts[color] -= 1
        return int(color)

    def add_counts(self, color_counts: np.ndarray) -> None:
        """Add a per-color count vector back into the pool (mating step)."""
        self.counts += color_counts


# --------------------------------------------------------------------------- #
# History records
# --------------------------------------------------------------------------- #
@dataclass
class RoundRecord:
    round: int
    sizes: np.ndarray            # size of every fish, before selection
    removed_idx: np.ndarray      # indices of the q removed (largest) fish
    survivor_sizes: np.ndarray   # sizes of the survivors
    pool_before: np.ndarray      # pool counts before mating/refill
    pool_after: np.ndarray       # pool counts after mating + refill
    survivor_color_counts: np.ndarray  # colors added to the pool this round
    result_sizes: np.ndarray     # sizes of the NEW population produced this round
    result_colors: np.ndarray    # color counts among the NEW population's alleles


@dataclass
class History:
    cfg: SimConfig
    init_pool: np.ndarray                       # pool before any draw
    init_pool_after: np.ndarray                 # pool after initial draw
    init_sizes: np.ndarray                      # sizes of the initial population
    init_colors: np.ndarray                     # color counts in initial population
    rounds: list[RoundRecord] = field(default_factory=list)
    exhausted_at: int | None = None             # round index if pool ran dry

    @property
    def completed_rounds(self) -> int:
        return len(self.rounds)


# --------------------------------------------------------------------------- #
# Drawing fish
# --------------------------------------------------------------------------- #
def _draw_fish(pool: GenePool, cfg: SimConfig, rng: np.random.Generator):
    """Draw one fish: a (k, 2) array of allele color numbers.

    Returns ``(alleles, ok)`` where ``ok`` is False if the pool was exhausted
    mid-draw (in which case ``alleles`` may contain zeros).
    """
    alleles = np.zeros((cfg.k, 2), dtype=np.int64)
    ok = True
    for g in range(cfg.k):
        for a in range(2):
            color = pool.draw_allele(g, rng)
            alleles[g, a] = color
            if color == 0:
                ok = False
    return alleles, ok


def _fish_size(alleles: np.ndarray) -> int:
    """Size = sum of allele color numbers (== the numbers they carry)."""
    return int(alleles.sum())


def _color_counts(fishes: np.ndarray, cfg: SimConfig) -> np.ndarray:
    """Count colors across a stack of fish (shape (n, k, 2))."""
    counts = np.zeros(cfg.n_colors + 1, dtype=np.int64)
    if len(fishes):
        flat = fishes.reshape(-1)
        for c in cfg.colors:
            counts[c] = int((flat == c).sum())
    return counts


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate(config: SimConfig) -> History:
    """Run the full simulation and return its recorded history."""
    config.validate()
    rng = np.random.default_rng(config.seed)
    pool = GenePool(config)

    init_pool = pool.snapshot()

    # --- initial population ------------------------------------------------ #
    population = []          # list of (k, 2) allele arrays
    exhausted = False
    for _ in range(config.N):
        alleles, ok = _draw_fish(pool, config, rng)
        population.append(alleles)
        if not ok:
            exhausted = True
    population = np.array(population)

    init_sizes = np.array([_fish_size(f) for f in population])
    history = History(
        cfg=config,
        init_pool=init_pool,
        init_pool_after=pool.snapshot(),
        init_sizes=init_sizes,
        init_colors=_color_counts(population, config),
    )
    if exhausted:
        history.exhausted_at = 0
        return history

    # --- rounds ------------------------------------------------------------ #
    for r in range(1, config.R + 1):
        sizes = np.array([_fish_size(f) for f in population])
        pool_before = pool.snapshot()

        # 1. selection: remove the q largest (ties broken by index, stable)
        order = np.argsort(sizes, kind="stable")     # ascending
        survivor_idx = order[: config.N - config.q]
        removed_idx = order[config.N - config.q :]
        survivors = population[survivor_idx]
        survivor_sizes = sizes[survivor_idx]

        # 2. mating: survivors reproduce -> mint their color counts into the pool
        scc = _color_counts(survivors, config)
        pool.add_counts(scc)

        # 3. refill to N
        if config.mode == "overlapping":
            # Survivors stay alive as individuals (they keep their physical
            # chips); only the q-fish deficit is redrawn.  Pool-neutral:
            # +scc minted here, -2k*q drawn below.
            keep = list(survivors)
            n_new = config.q
        else:  # nonoverlapping
            # The whole generation is replaced, so the survivors also DISSOLVE
            # back into the pool, returning their physical chips (== scc again).
            # The q removed fish are eaten and do not return; the +scc mint in
            # step 2 exactly replaces the chips they carried off, so the pool is
            # conserved (returns to its pre-draw size) and never exhausts.
            pool.add_counts(scc)
            keep = []
            n_new = config.N

        new_fish = []
        round_exhausted = False
        for _ in range(n_new):
            alleles, ok = _draw_fish(pool, config, rng)
            new_fish.append(alleles)
            if not ok:
                round_exhausted = True

        population = np.array(keep + new_fish) if keep else np.array(new_fish)
        result_sizes = np.array([_fish_size(f) for f in population])

        history.rounds.append(
            RoundRecord(
                round=r,
                sizes=sizes,
                removed_idx=removed_idx,
                survivor_sizes=survivor_sizes,
                pool_before=pool_before,
                pool_after=pool.snapshot(),
                survivor_color_counts=scc,
                result_sizes=result_sizes,
                result_colors=_color_counts(population, config),
            )
        )

        if round_exhausted:
            history.exhausted_at = r
            break

    return history


# --------------------------------------------------------------------------- #
# Text summary
# --------------------------------------------------------------------------- #
def summarize(history: History) -> str:
    cfg = history.cfg
    lines = []
    lines.append("=" * 64)
    lines.append(
        f"Fische simulation  |  N={cfg.N} q={cfg.q} R={cfg.R} k={cfg.k} "
        f"chips/color={cfg.chips_per_color}  mode={cfg.mode}  seed={cfg.seed}"
    )
    lines.append("=" * 64)
    lines.append(
        f"colors per gene: "
        + ", ".join(f"gene{g}->{cfg.gene_colors(g)}" for g in range(cfg.k))
    )
    lines.append(
        f"initial pool total = {int(history.init_pool.sum())} chips "
        f"({cfg.chips_per_color} x {cfg.n_colors} colors)"
    )
    lines.append(
        f"initial population: mean size = {history.init_sizes.mean():.2f}, "
        f"min = {history.init_sizes.min()}, max = {history.init_sizes.max()}"
    )
    lines.append("-" * 64)
    mult = 2 if cfg.mode == "nonoverlapping" else 1
    for rec in history.rounds:
        added = int(rec.survivor_color_counts.sum()) * mult
        pool_tot = int(rec.pool_after.sum())
        lines.append(
            f"round {rec.round}: pop mean size {rec.sizes.mean():5.2f} "
            f"(min {rec.sizes.min()}, max {rec.sizes.max()})  | "
            f"removed {len(rec.removed_idx)} biggest "
            f"(>= {rec.sizes[rec.removed_idx].min()})  | "
            f"survivors mean {rec.survivor_sizes.mean():5.2f}  | "
            f"+{added} chips -> pool {pool_tot}"
        )
    if history.exhausted_at is not None:
        lines.append("-" * 64)
        lines.append(
            f"!! gene pool EXHAUSTED at round {history.exhausted_at} "
            f"(a gene ran out of chips). Stopped early."
        )
    lines.append("=" * 64)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Visualization
# --------------------------------------------------------------------------- #
def plot_dashboard(history: History, save_path: str | None = None, show: bool = False):
    import matplotlib.pyplot as plt

    cfg = history.cfg
    color_map = plt.colormaps["tab10"]
    col_color = {c: color_map((c - 1) % 10) for c in cfg.colors}

    # x: round 0 (initial) .. R
    rounds_x = list(range(0, history.completed_rounds + 1))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        f"Fische population simulation  —  N={cfg.N}, q={cfg.q}, k={cfg.k}, "
        f"mode={cfg.mode}, seed={cfg.seed}",
        fontsize=15,
        fontweight="bold",
    )

    # --- Panel 1: size distribution per round (before selection) ---------- #
    ax = axes[0, 0]
    all_sizes = [history.init_sizes] + [r.sizes for r in history.rounds]
    positions = rounds_x
    parts = ax.violinplot(all_sizes, positions=positions, widths=0.7,
                          showmeans=False, showextrema=False)
    for pc in parts["bodies"]:
        pc.set_facecolor("#88a")
        pc.set_alpha(0.4)
    # scatter individual fish; mark removed ones in red
    for x, sizes in zip(positions, all_sizes):
        jitter = (np.arange(len(sizes)) - len(sizes) / 2) * 0.0
        ax.scatter([x] * len(sizes) + np.random.uniform(-0.12, 0.12, len(sizes)),
                   sizes, s=18, color="#445", alpha=0.6, zorder=3)
    for rec in history.rounds:
        rem = rec.sizes[rec.removed_idx]
        ax.scatter([rec.round] * len(rem)
                   + np.random.uniform(-0.12, 0.12, len(rem)),
                   rem, s=36, facecolors="none", edgecolors="crimson",
                   linewidths=1.6, zorder=4,
                   label="removed (largest q)" if rec.round == 1 else None)
    means = [s.mean() for s in all_sizes]
    ax.plot(positions, means, "o-", color="darkgreen", lw=2,
            label="mean size", zorder=5)
    ax.set_title("Fish size distribution per generation")
    ax.set_xlabel("generation (0 = initial)")
    ax.set_ylabel("fish size (sum of allele numbers)")
    ax.set_xticks(positions)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # --- Panel 2: mean / min / max size trajectory ------------------------ #
    ax = axes[0, 1]
    mins = [s.min() for s in all_sizes]
    maxs = [s.max() for s in all_sizes]
    ax.fill_between(positions, mins, maxs, alpha=0.18, color="steelblue",
                    label="min–max range")
    ax.plot(positions, means, "o-", color="navy", lw=2, label="mean size")
    # theoretical min/max possible size for reference
    min_possible = sum(cfg.gene_colors(g)[0] for g in range(cfg.k)) * 2
    max_possible = sum(cfg.gene_colors(g)[1] for g in range(cfg.k)) * 2
    ax.axhline(min_possible, ls=":", color="green", alpha=0.7,
               label=f"min possible ({min_possible})")
    ax.axhline(max_possible, ls=":", color="red", alpha=0.7,
               label=f"max possible ({max_possible})")
    ax.set_title("Selection pressure: size shrinks over generations")
    ax.set_xlabel("generation")
    ax.set_ylabel("fish size")
    ax.set_xticks(positions)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)

    # --- Panel 3: gene-pool composition over time ------------------------- #
    ax = axes[1, 0]
    pools = [history.init_pool_after] + [r.pool_after for r in history.rounds]
    pool_x = rounds_x
    # stacked bars of per-color counts
    bottom = np.zeros(len(pool_x))
    width = 0.6
    for c in cfg.colors:
        vals = np.array([p[c] for p in pools])
        ax.bar(pool_x, vals, width, bottom=bottom, color=col_color[c],
               edgecolor="white", linewidth=0.4, label=f"color {c}")
        bottom += vals
    ax.set_title("Gene-pool composition (chips per color)")
    ax.set_xlabel("generation (pool after refill)")
    ax.set_ylabel("chips in pool")
    ax.set_xticks(pool_x)
    ax.legend(ncol=cfg.k, fontsize=8, title="colors (low=odd, high=even)")
    ax.grid(alpha=0.3, axis="y")

    # --- Panel 4: within-gene allele frequency (low color share) ---------- #
    ax = axes[1, 1]
    for g in range(cfg.k):
        c_low, c_high = cfg.gene_colors(g)
        freqs = []
        for p in pools:
            tot = p[c_low] + p[c_high]
            freqs.append(p[c_low] / tot if tot > 0 else np.nan)
        ax.plot(pool_x, freqs, "o-", color=col_color[c_low], lw=2,
                label=f"gene {g}: P(color {c_low})")
    ax.axhline(0.5, ls="--", color="gray", alpha=0.7, label="start (0.5)")
    ax.set_ylim(0, 1)
    ax.set_title("Allele frequency of the 'small' color per gene")
    ax.set_xlabel("generation")
    ax.set_ylabel("share of low-number color in pool")
    ax.set_xticks(pool_x)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"saved figure -> {save_path}")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------- #
# Multi-seed ensembles
# --------------------------------------------------------------------------- #
def _normalize_size(mean_size: float, cfg: SimConfig) -> float:
    """Map a mean fish size to [0, 1].

    0 = every allele is the small color of its gene (size = 2k^2),
    1 = every allele is the large color           (size = 2k^2 + 2k).
    The size range is always 2k, so this is comparable across k.
    """
    lo = 2 * cfg.k ** 2
    span = 2 * cfg.k
    return (mean_size - lo) / span


def _pool_small_freq(pool: np.ndarray, cfg: SimConfig) -> float:
    """Mean over genes of the share of the low (odd) color in the pool."""
    fr = []
    for g in range(cfg.k):
        c_low, c_high = cfg.gene_colors(g)
        tot = pool[c_low] + pool[c_high]
        if tot > 0:
            fr.append(pool[c_low] / tot)
    return float(np.mean(fr)) if fr else np.nan


def trajectories(history: History) -> dict:
    """Extract per-generation (0..R) scalar trajectories from one run.

    Generations that never ran (early pool exhaustion) are padded with NaN so
    every run yields equal-length arrays.
    """
    cfg = history.cfg
    R = cfg.R
    mean_size = np.full(R + 1, np.nan)
    norm_size = np.full(R + 1, np.nan)
    small_freq = np.full(R + 1, np.nan)

    # Generation 0 = the initial population and the pool right after it was drawn.
    mean_size[0] = history.init_sizes.mean()
    norm_size[0] = _normalize_size(mean_size[0], cfg)
    small_freq[0] = _pool_small_freq(history.init_pool_after, cfg)

    for rec in history.rounds:
        # Generation r = the population PRODUCED by round r and the pool after
        # that round's refill -- both describe the same post-round state.
        i = rec.round
        mean_size[i] = rec.result_sizes.mean()
        norm_size[i] = _normalize_size(mean_size[i], cfg)
        small_freq[i] = _pool_small_freq(rec.pool_after, cfg)

    return {"mean_size": mean_size, "norm_size": norm_size,
            "small_freq": small_freq}


def run_ensemble(config: SimConfig, n_seeds: int, base_seed: int = 0) -> dict:
    """Run ``n_seeds`` independent simulations and stack their trajectories.

    Returns a dict of arrays with shape ``(n_seeds, R + 1)``.
    """
    keys = ("mean_size", "norm_size", "small_freq")
    out = {key: np.empty((n_seeds, config.R + 1)) for key in keys}
    for s in range(n_seeds):
        cfg = SimConfig(**{**config.__dict__, "seed": base_seed + s})
        traj = trajectories(simulate(cfg))
        for key in keys:
            out[key][s] = traj[key]
    return out


def _band(arr: np.ndarray):
    """Return (mean, p10, p25, p75, p90) along axis 0, NaN-aware."""
    mean = np.nanmean(arr, axis=0)
    p10, p25, p75, p90 = np.nanpercentile(arr, [10, 25, 75, 90], axis=0)
    return mean, p10, p25, p75, p90


# --------------------------------------------------------------------------- #
# Multi-seed visualization (single config)
# --------------------------------------------------------------------------- #
def plot_ensemble(config: SimConfig, n_seeds: int = 500,
                  save_path: str | None = None, show: bool = False):
    import matplotlib.pyplot as plt

    ens = run_ensemble(config, n_seeds)
    gens = np.arange(config.R + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        f"Multi-seed ensemble ({n_seeds} runs)  —  N={config.N}, q={config.q}, "
        f"k={config.k}, mode={config.mode}",
        fontsize=14, fontweight="bold",
    )

    def draw(ax, arr, ylabel, title, color):
        mean, p10, p25, p75, p90 = _band(arr)
        ax.fill_between(gens, p10, p90, color=color, alpha=0.15,
                        label="10–90 pct")
        ax.fill_between(gens, p25, p75, color=color, alpha=0.30,
                        label="25–75 pct")
        ax.plot(gens, mean, "o-", color=color, lw=2.3, label="mean")
        ax.set_xlabel("generation")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(gens)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)

    draw(axes[0], ens["mean_size"], "mean fish size",
         "Mean fish size over generations", "navy")
    min_p = 2 * config.k ** 2
    max_p = 2 * config.k ** 2 + 2 * config.k
    axes[0].axhline(min_p, ls=":", color="green", alpha=0.6)
    axes[0].axhline(max_p, ls=":", color="red", alpha=0.6)

    draw(axes[1], ens["small_freq"], "small-color frequency in pool",
         "Allele frequency of small colors (avg over genes)", "darkorange")
    axes[1].axhline(0.5, ls="--", color="gray", alpha=0.7)
    axes[1].set_ylim(0.3, 1.0)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"saved figure -> {save_path}")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------- #
# k-sweep analysis
# --------------------------------------------------------------------------- #
def k_sweep(k_values, base: SimConfig, n_seeds: int = 500) -> dict:
    """Run a multi-seed ensemble for every k in ``k_values``."""
    results = {}
    for k in k_values:
        cfg = SimConfig(**{**base.__dict__, "k": k})
        results[k] = run_ensemble(cfg, n_seeds)
    return results


def analyze_k_sweep(k_values, base: SimConfig, n_seeds: int = 500) -> str:
    res = k_sweep(k_values, base, n_seeds)
    lines = []
    lines.append("=" * 78)
    lines.append(
        f"k-sweep analysis  |  N={base.N} q={base.q} R={base.R} "
        f"mode={base.mode}  seeds={n_seeds}"
    )
    lines.append("=" * 78)
    header = (f"{'k':>2} | {'size range':>12} | {'norm size g0':>12} | "
              f"{'norm size gR':>12} | {'Δ norm':>7} | {'small-freq gR':>13}")
    lines.append(header)
    lines.append("-" * 78)
    summary = {}
    for k in k_values:
        ens = res[k]
        ns0 = np.nanmean(ens["norm_size"][:, 0])
        nsR = np.nanmean(ens["norm_size"][:, -1])
        sf0 = np.nanmean(ens["small_freq"][:, 0])
        sfR = np.nanmean(ens["small_freq"][:, -1])
        lo, hi = 2 * k ** 2, 2 * k ** 2 + 2 * k
        summary[k] = dict(ns0=ns0, nsR=nsR, dnorm=ns0 - nsR, sfR=sfR,
                          dfreq=sfR - sf0)
        lines.append(
            f"{k:>2} | {f'{lo}-{hi}':>12} | {ns0:>12.3f} | {nsR:>12.3f} | "
            f"{ns0 - nsR:>7.3f} | {sfR:>13.3f}"
        )
    lines.append("-" * 78)
    lines.append(
        "Δ norm = drop in normalized mean size over R rounds "
        "(higher = stronger adaptation toward small fish)."
    )
    lines.append(
        "small-freq gR = pooled frequency of the small color after R rounds "
        "(starts at 0.50)."
    )
    lines.append("=" * 78)
    return "\n".join(lines), res, summary


def plot_k_sweep(k_values, base: SimConfig, n_seeds: int = 500,
                 res: dict | None = None, summary: dict | None = None,
                 save_path: str | None = None, show: bool = False):
    import matplotlib.pyplot as plt

    if res is None:
        res = k_sweep(k_values, base, n_seeds)
    if summary is None:
        summary = {}
        for k in k_values:
            ens = res[k]
            summary[k] = dict(
                dnorm=np.nanmean(ens["norm_size"][:, 0])
                - np.nanmean(ens["norm_size"][:, -1]),
                sfR=np.nanmean(ens["small_freq"][:, -1]),
                sf0=np.nanmean(ens["small_freq"][:, 0]),
            )

    gens = np.arange(base.R + 1)
    cmap = plt.colormaps["viridis"]
    kcol = {k: cmap(i / max(1, len(k_values) - 1))
            for i, k in enumerate(k_values)}

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        f"How dynamics change with number of genes k  —  N={base.N}, "
        f"q={base.q}, R={base.R}, mode={base.mode}, {n_seeds} seeds",
        fontsize=15, fontweight="bold",
    )

    # Panel A: normalized mean size (comparable across k)
    ax = axes[0, 0]
    for k in k_values:
        m, p10, p25, p75, p90 = _band(res[k]["norm_size"])
        ax.fill_between(gens, p25, p75, color=kcol[k], alpha=0.12)
        ax.plot(gens, m, "o-", color=kcol[k], lw=2.2, label=f"k={k}")
    ax.axhline(0.5, ls="--", color="gray", alpha=0.6)
    ax.set_title("Normalized mean size (0 = all small, 1 = all big)")
    ax.set_xlabel("generation"); ax.set_ylabel("normalized mean size")
    ax.set_xticks(gens); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    ax.legend(title="genes", fontsize=9)

    # Panel B: small-color allele frequency in pool
    ax = axes[0, 1]
    for k in k_values:
        m, p10, p25, p75, p90 = _band(res[k]["small_freq"])
        ax.fill_between(gens, p25, p75, color=kcol[k], alpha=0.12)
        ax.plot(gens, m, "o-", color=kcol[k], lw=2.2, label=f"k={k}")
    ax.axhline(0.5, ls="--", color="gray", alpha=0.6)
    ax.set_title("Small-color allele frequency (avg over genes)")
    ax.set_xlabel("generation"); ax.set_ylabel("small-color frequency")
    ax.set_xticks(gens); ax.set_ylim(0.45, 1.0); ax.grid(alpha=0.3)
    ax.legend(title="genes", fontsize=9)

    # Panel C: absolute mean size (different ranges per k)
    ax = axes[1, 0]
    for k in k_values:
        m, *_ = _band(res[k]["mean_size"])
        ax.plot(gens, m, "o-", color=kcol[k], lw=2.2, label=f"k={k}")
        ax.axhline(2 * k ** 2, ls=":", color=kcol[k], alpha=0.5)
    ax.set_title("Absolute mean size (dotted = min possible per k)")
    ax.set_xlabel("generation"); ax.set_ylabel("mean fish size")
    ax.set_xticks(gens); ax.grid(alpha=0.3)
    ax.legend(title="genes", fontsize=9)

    # Panel D: end-state adaptation vs k (the dilution effect)
    ax = axes[1, 1]
    ks = list(k_values)
    dnorm = [summary[k]["dnorm"] for k in ks]
    dfreq = [summary[k]["sfR"] - summary[k].get("sf0", 0.5) for k in ks]
    x = np.arange(len(ks)); w = 0.38
    b1 = ax.bar(x - w / 2, dnorm, w, color="steelblue",
                label="Δ normalized size (g0→gR)")
    b2 = ax.bar(x + w / 2, dfreq, w, color="indianred",
                label="Δ small-color freq (g0→gR)")
    ax.bar_label(b1, fmt="%.3f", fontsize=8)
    ax.bar_label(b2, fmt="%.3f", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_title("Adaptation after R rounds vs number of genes")
    ax.set_ylabel("change over the run")
    ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"saved figure -> {save_path}")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------- #
# Spaghetti plots (one thin line per simulation run)
# --------------------------------------------------------------------------- #
def run_spaghetti(config: SimConfig, n_seeds: int, base_seed: int = 0) -> dict:
    """Per-run trajectories for the spaghetti figure.

    Tracks, per generation 0..R and for the LARGEST gene (index k-1):
      * mean_size  : average size of the N fish
      * low_freq   : frequency of the gene's lower number among the population
      * high_freq  : frequency of the gene's higher number among the population
    Returns arrays of shape (n_seeds, R + 1).
    """
    gene = config.k - 1
    c_low, c_high = config.gene_colors(gene)
    R = config.R
    out = {key: np.empty((n_seeds, R + 1))
           for key in ("mean_size", "low_freq", "high_freq")}

    def pop_freqs(colors):
        lo, hi = colors[c_low], colors[c_high]
        tot = lo + hi
        return (lo / tot, hi / tot) if tot else (np.nan, np.nan)

    for s in range(n_seeds):
        cfg = SimConfig(**{**config.__dict__, "seed": base_seed + s})
        h = simulate(cfg)
        out["mean_size"][s, 0] = h.init_sizes.mean()
        lo, hi = pop_freqs(h.init_colors)
        out["low_freq"][s, 0], out["high_freq"][s, 0] = lo, hi
        for rec in h.rounds:
            i = rec.round
            out["mean_size"][s, i] = rec.result_sizes.mean()
            lo, hi = pop_freqs(rec.result_colors)
            out["low_freq"][s, i], out["high_freq"][s, i] = lo, hi
    return out


def plot_spaghetti(config: SimConfig, n_seeds: int = 300,
                   save_path: str | None = None, show: bool = False):
    import matplotlib.pyplot as plt

    data = run_spaghetti(config, n_seeds)
    gens = np.arange(config.R + 1)
    gene = config.k - 1
    c_low, c_high = config.gene_colors(gene)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        f"{n_seeds} runs (overlapping)  —  N={config.N}, q={config.q}, "
        f"R={config.R}, k={config.k}   |   largest gene = gene {gene} "
        f"(numbers {c_low} & {c_high})",
        fontsize=14, fontweight="bold",
    )

    # --- left: average fish size, one thin line per run ------------------- #
    ax = axes[0]
    ax.plot(gens, data["mean_size"].T, color="steelblue", lw=0.5, alpha=0.08)
    ax.plot(gens, data["mean_size"].mean(axis=0), color="navy", lw=2.6,
            label="mean over runs")
    min_p = 2 * config.k ** 2
    max_p = 2 * config.k ** 2 + 2 * config.k
    ax.axhline(min_p, ls=":", color="green", alpha=0.7,
               label=f"min possible ({min_p})")
    ax.axhline(max_p, ls=":", color="red", alpha=0.7,
               label=f"max possible ({max_p})")
    ax.set_title("Average size of the 12 fish (one line per run)")
    ax.set_xlabel("generation"); ax.set_ylabel("average fish size")
    ax.set_xticks(gens); ax.grid(alpha=0.3); ax.legend(fontsize=9)

    # --- right: largest-gene allele frequencies, one thin line per run ---- #
    ax = axes[1]
    ax.plot(gens, data["low_freq"].T, color="tab:blue", lw=0.5, alpha=0.08)
    ax.plot(gens, data["high_freq"].T, color="tab:red", lw=0.5, alpha=0.08)
    ax.plot(gens, data["low_freq"].mean(axis=0), color="darkblue", lw=2.6,
            label=f"lower number ({c_low}) — mean")
    ax.plot(gens, data["high_freq"].mean(axis=0), color="darkred", lw=2.6,
            label=f"higher number ({c_high}) — mean")
    ax.axhline(0.5, ls="--", color="gray", alpha=0.7)
    ax.set_ylim(0, 1)
    ax.set_title(f"Allele frequency in gene {gene} (numbers {c_low} & {c_high})")
    ax.set_xlabel("generation"); ax.set_ylabel("frequency among the 12 fish")
    ax.set_xticks(gens); ax.grid(alpha=0.3); ax.legend(fontsize=9)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        print(f"saved figure -> {save_path}")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------- #
# Publication-ready figure (German, 2x2)
# --------------------------------------------------------------------------- #
def plot_publication(n_seeds: int = 300, base_seed: int = 0,
                     pdf_path: str = "fische_publikation.pdf",
                     png_path: str = "fische_publikation.png",
                     show: bool = False):
    """Single, polished 2x2 figure (German labels) combining all four panels.

    Rows  = number of genes  (top: three genes, bottom: two genes).
    Cols  = average fish size  |  allele frequency of the largest gene.
    Each panel shows 300 thin per-run lines plus a bold ensemble mean.
    Mode is overlapping throughout.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    # ---- colorblind-safe Okabe-Ito palette ---- #
    BLUE = "#0072B2"     # niedrigere Zahl / Größe
    BLUE_DARK = "#04395E"
    ORANGE = "#E69F00"   # höhere Zahl
    ORANGE_DARK = "#9A6A00"
    GREY = "#5A5A5A"

    de_decimal = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))

    style = {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11.5,
        "axes.labelweight": "medium",
        "legend.fontsize": 8.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "0.8",
        "figure.dpi": 130,
    }

    base = dict(N=12, q=6, R=4, chips_per_color=12, mode="overlapping")
    gene_rows = [(3, "Drei Gene pro Fisch"), (2, "Zwei Gene pro Fisch")]

    with mpl.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.6))
        fig.subplots_adjust(left=0.135, right=0.975, top=0.855, bottom=0.072,
                            hspace=0.30, wspace=0.215)

        fig.suptitle(
            "Selektion gegen große Fische: Entwicklung über vier Generationen",
            fontsize=15.5, fontweight="bold", y=0.975,
        )
        fig.text(0.5, 0.928,
                 "Dreihundert Simulationsläufe je Variante · überlappende "
                 "Generationen · zwölf Fische pro Generation",
                 ha="center", va="center", fontsize=10.5, color=GREY)

        panel_tags = [["a", "b"], ["c", "d"]]

        for row, (k, row_label) in enumerate(gene_rows):
            cfg = SimConfig(k=k, **base)
            data = run_spaghetti(cfg, n_seeds, base_seed=base_seed)
            gens = np.arange(cfg.R + 1)
            gene = cfg.k - 1
            c_low, c_high = cfg.gene_colors(gene)

            # ---------- left: average fish size ---------- #
            ax = axes[row, 0]
            ax.plot(gens, data["mean_size"].T, color=BLUE, lw=0.5, alpha=0.05)
            ax.plot(gens, data["mean_size"].mean(axis=0), color=BLUE_DARK,
                    lw=2.8, solid_capstyle="round")
            min_p = 2 * cfg.k ** 2
            max_p = 2 * cfg.k ** 2 + 2 * cfg.k
            ax.axhline(min_p, ls=(0, (4, 3)), color=GREY, lw=1.0)
            ax.axhline(max_p, ls=(0, (4, 3)), color=GREY, lw=1.0)
            ax.set_ylabel("Durchschnittliche Fischgröße")
            ax.set_xticks(gens)
            ax.margins(x=0.02)
            ax.set_ylim(min_p - 0.6, max_p + 0.6)
            size_handles = [
                Line2D([], [], color=BLUE, lw=1.4, alpha=0.5,
                       label="Einzelne Läufe"),
                Line2D([], [], color=BLUE_DARK, lw=2.8,
                       label="Mittelwert über alle Läufe"),
                Line2D([], [], color=GREY, lw=1.0, ls=(0, (4, 3)),
                       label=f"Kleinstmögliche Größe ({min_p})"),
                Line2D([], [], color=GREY, lw=1.0, ls=(0, (4, 3)),
                       label=f"Größtmögliche Größe ({max_p})"),
            ]
            ax.legend(handles=size_handles, loc="upper right")

            # ---------- right: allele frequency, largest gene ---------- #
            ax = axes[row, 1]
            ax.plot(gens, data["low_freq"].T, color=BLUE, lw=0.5, alpha=0.05)
            ax.plot(gens, data["high_freq"].T, color=ORANGE, lw=0.5, alpha=0.05)
            ax.plot(gens, data["low_freq"].mean(axis=0), color=BLUE_DARK,
                    lw=2.8, solid_capstyle="round")
            ax.plot(gens, data["high_freq"].mean(axis=0), color=ORANGE_DARK,
                    lw=2.8, solid_capstyle="round")
            ax.axhline(0.5, ls=(0, (1, 2)), color=GREY, lw=1.0)
            ax.set_ylabel("Häufigkeit im größten Gen")
            ax.set_ylim(0, 1)
            ax.set_xticks(gens)
            ax.margins(x=0.02)
            ax.yaxis.set_major_formatter(de_decimal)
            freq_handles = [
                Line2D([], [], color=BLUE_DARK, lw=2.8,
                       label=f"Niedrigere Zahl ({c_low}) – Mittelwert"),
                Line2D([], [], color=ORANGE_DARK, lw=2.8,
                       label=f"Höhere Zahl ({c_high}) – Mittelwert"),
                Line2D([], [], color=BLUE, lw=1.4, alpha=0.5,
                       label="Einzelne Läufe"),
                Line2D([], [], color=GREY, lw=1.0, ls=(0, (1, 2)),
                       label="Startwert 0,5"),
            ]
            ax.legend(handles=freq_handles, loc="upper left",
                      bbox_to_anchor=(0.012, 0.99))

            # x-labels only on the bottom row
            if row == len(gene_rows) - 1:
                axes[row, 0].set_xlabel("Generation")
                axes[row, 1].set_xlabel("Generation")

            # bold row label on the far left, vertically centered on the row
            pos = axes[row, 0].get_position()
            fig.text(0.028, (pos.y0 + pos.y1) / 2, row_label, rotation=90,
                     va="center", ha="center", fontsize=13.5,
                     fontweight="bold")

            # panel tags (a)–(d)
            for col in range(2):
                axes[row, col].text(
                    -0.025, 1.015, panel_tags[row][col],
                    transform=axes[row, col].transAxes,
                    fontsize=13, fontweight="bold", va="bottom", ha="right")

        fig.savefig(pdf_path, bbox_inches="tight")
        print(f"saved figure -> {pdf_path}")
        fig.savefig(png_path, dpi=600, bbox_inches="tight")
        print(f"saved figure -> {png_path}")
        if show:
            plt.show()
    return fig


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    import argparse

    p = argparse.ArgumentParser(description="Fische population simulation")
    p.add_argument("--N", type=int, default=12)
    p.add_argument("--q", type=int, default=6)
    p.add_argument("--R", type=int, default=4)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--chips", type=int, default=12, dest="chips_per_color")
    p.add_argument("--mode", choices=["overlapping", "nonoverlapping"],
                   default="overlapping")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="fische_dashboard.png")
    p.add_argument("--show", action="store_true")
    p.add_argument("--analysis", action="store_true",
                   help="run multi-seed ensemble + k-sweep analysis")
    p.add_argument("--seeds", type=int, default=500,
                   help="number of seeds for ensemble/analysis")
    args = p.parse_args()

    cfg = SimConfig(
        N=args.N, q=args.q, R=args.R, k=args.k,
        chips_per_color=args.chips_per_color, mode=args.mode, seed=args.seed,
    )

    if not args.analysis:
        history = simulate(cfg)
        print(summarize(history))
        plot_dashboard(history, save_path=args.out, show=args.show)
        return

    # ---- multi-seed ensemble for the base config ---- #
    plot_ensemble(cfg, n_seeds=args.seeds,
                  save_path=f"fische_ensemble_{args.mode}.png", show=args.show)

    # ---- k-sweep analysis (k = 1..4) ---- #
    k_values = [1, 2, 3, 4]
    report, res, summary = analyze_k_sweep(k_values, cfg, n_seeds=args.seeds)
    print(report)
    plot_k_sweep(k_values, cfg, n_seeds=args.seeds, res=res, summary=summary,
                 save_path=f"fische_ksweep_{args.mode}.png", show=args.show)


if __name__ == "__main__":
    main()
