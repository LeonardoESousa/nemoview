"""Validated, session-local adapter for NEMO's twocalc Molecule API.

All spectra are retained in energy units; display conversions never mutate NEMO
results. No notebook, matplotlib, or Streamlit imports are needed here.
"""
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO, StringIO
import csv
import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from nemo.kinetics import kinetics, relaxation_targets, relaxation_yields

HC = 1239.84193
MAX_BYTES = 40 * 1024 * 1024
MAX_ROWS = 20000
MAX_STATES = 30


@dataclass
class Upload:
    filename: str
    content: bytes
    digest: str
    state: str
    rows: int


def validate_upload(filename, content):
    if not content or len(content) > MAX_BYTES:
        raise ValueError("Each ensemble must be nonempty and at most 40 MB.")
    try:
        text = content.decode("utf-8-sig")
        header = next(csv.reader(StringIO(text)))
        if len(header) != len(set(header)):
            raise ValueError("Duplicate column names are not supported.")
        data = pd.read_csv(StringIO(text), nrows=MAX_ROWS + 1)
    except (UnicodeError, pd.errors.ParserError, StopIteration) as exc:
        raise ValueError("Use a UTF-8, comma-separated NEMO .lx ensemble.") from exc
    if data.empty or len(data) > MAX_ROWS:
        raise ValueError(f"Use 1–{MAX_ROWS:,} geometries per file.")
    required = {"ensemble", "geometry", "kbT", "gamma_s0"}
    missing = required - set(data)
    energies = [c for c in data if re.fullmatch(r"e_[st]\d+", c)]
    for c in energies:
        missing.update({"chi_" + c[2:], "gamma_" + c[2:]} - set(data))
    if missing or not energies:
        raise ValueError("This file is not a twocalc ensemble. Generate it with NEMO twocalc; "
                         "legacy d_s/d_t files cannot be converted by renaming columns. Missing: "
                         + ", ".join(sorted(missing or {"e_s1"})) + ".")
    states = data.ensemble.astype(str).str.upper().unique()
    if len(states) != 1 or not re.fullmatch(r"S\d+|T[1-9]\d*", states[0]):
        raise ValueError("Each file must contain one ensemble state (S0, S1, T1, …).")
    if data.ensemble.iloc[0] != states[0]:
        raise ValueError("Use uppercase ensemble state labels, such as S1.")
    for spin in "st":
        numbers = sorted(int(c[3:]) for c in energies if c.startswith("e_" + spin))
        if numbers and numbers != list(range(1, len(numbers) + 1)):
            raise ValueError("State columns must be contiguous, starting at state 1.")
        if len(numbers) > MAX_STATES:
            raise ValueError(f"At most {MAX_STATES} states per spin are supported.")
    if "pcm_correction" in data and (data.pcm_correction.nunique() != 1
            or not data.pcm_correction.isin(["both", "ss"]).all()):
        raise ValueError("Expected one PCM correction per ensemble (both or ss).")
    numeric = data.drop(columns=["ensemble", "pcm_correction"], errors="ignore").apply(
        pd.to_numeric, errors="coerce")
    # Missing optional dipole directions only disable angle-dependent channels.
    optional = [c for c in numeric if re.fullmatch(r"dmu_[st]\d+_[xyz]", c)]
    if (np.isinf(numeric.to_numpy()).any() or numeric.drop(columns=optional).isna().any().any()
            or (numeric[optional].isna() & data[optional].notna()).any().any()):
        raise ValueError("Numeric columns contain missing, nonnumeric, or infinite values.")
    if (data.kbT <= 0).any() or data.kbT.nunique() != 1:
        raise ValueError("kbT must be positive and constant within each ensemble.")
    if (data.filter(regex=r"^chi_") < 0).any(axis=None):
        raise ValueError("Susceptibilities must be nonnegative.")
    if data.geometry.duplicated().any() or (data.geometry % 1 != 0).any():
        raise ValueError("Geometry identifiers must be unique integers.")
    state = states[0]
    if state != "S0" and "e_" + state.lower() not in data:
        raise ValueError(f"The file has no energy column for {state}.")
    return Upload(filename, content, hashlib.sha256(content).hexdigest(), state, len(data))


def group_uploads(uploads, names, *, legacy_reorganization=False):
    from nemo.nemo import Molecule

    groups = OrderedDict()
    seen = set()
    for upload, name in zip(uploads, names):
        name = name.strip()
        if not name or len(name) > 80:
            raise ValueError("Give every file a molecule name (1–80 characters).")
        key = (name, upload.state)
        if key in seen:
            raise ValueError(f"{name} has two {upload.state} ensembles. Use different molecule names or remove one file.")
        seen.add(key)
        groups.setdefault(name, []).append(upload)
    if len(names) != len(uploads):
        raise ValueError("Every uploaded file needs a molecule name.")
    molecules = {}
    # NEMO readers can require filesystem paths (not BytesIO), especially on
    # Windows. Constructors load eagerly, so temporary files can be removed.
    with TemporaryDirectory(prefix="nemoview-") as directory:
        for index, (name, files) in enumerate(groups.items()):
            paths = []
            for number, upload in enumerate(files):
                path = Path(directory) / f"{index}-{number}.lx"
                path.write_bytes(upload.content)
                paths.append(str(path))
            try:
                molecules[name] = Molecule(*paths, name=name, legacy_reorganization=legacy_reorganization)
            except Exception as exc:
                raise ValueError(
                    "NEMO could not read these ensembles. This dashboard requires "
                    "the CSV-based twocalc revision pinned in pyproject.toml. "
                    "Reinstall the patched project with: python -m pip install --upgrade -e . "
                    f"Reader details: {exc}"
                ) from exc
    return molecules


class Workspace:
    """Per-session, bounded result cache; mutable Molecules are never global."""
    def __init__(self, molecules):
        self.molecules = molecules
        self.cache = OrderedDict()

    def calculate(self, name, operation, state, eps, nr, temperature=None,
                  average=False, nstates=-1, limits=None):
        if eps < 1 or nr < 1 or nr * nr > eps + 1e-10:
            raise ValueError("Use ε ≥ n², with ε and n at least 1.")
        key = (name, operation, None if operation == "rates" else state, eps, nr, temperature, average, nstates, limits)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        mol = self.molecules[name]
        originals = {s: ens.data.kbT.copy() for s, ens in mol.ensembles.items()}
        try:
            if temperature is not None:
                for ens in mol.ensembles.values():
                    ens.data["kbT"] = float(temperature) * 8.617333262e-5
            if operation == "emission":
                # This panel only needs radiative quantities, even for early
                # 2.x files that lack the dmu vectors required for ISC.
                from nemo.analysis import rates
                spectrum, detail = rates(state, (eps, nr), mol.ensemble(state).data,
                                         detailed=True, radiative_only=True)
                result = None, spectrum, detail
            elif operation == "absorption":
                result = mol.complete_abs(state, (eps, nr), nstates=nstates)
            elif operation == "rates":
                result = mol.rates((eps, nr), ensemble_average=average, states=limits)
            else:
                result = mol.breakdown(state, (eps, nr))
        finally:
            # Restore by state because removing S0 can change insertion order.
            for s, values in originals.items():
                mol.ensembles[s].data["kbT"] = values
        self.cache[key] = result
        while len(self.cache) > 12:
            self.cache.popitem(last=False)
        return result

def spectrum_display(spectrum, emission, wavelength):
    out = spectrum.copy()
    out = out.loc[out.Energy > 0].copy()
    if wavelength:
        energy = out.Energy.to_numpy().copy()
        out["Energy"] = HC / energy
        if emission:
            # dR/dλ = dR/dE * |dE/dλ|. The twocalc helper currently
            # uses its reciprocal, so explicitly use the density Jacobian.
            out["Diffrate"] *= energy**2 / HC
            out["Error"] *= energy**2 / HC
    return out.sort_values("Energy").reset_index(drop=True)


def spectrum_color(wavelength, intensity):
    """CIE 1931 self-luminous color; normalize luminance before sRGB mapping."""
    import colour

    x, y = np.asarray(wavelength, float), np.asarray(intensity, float)
    valid = np.isfinite(x) & np.isfinite(y) & (y >= 0)
    x, y = x[valid], y[valid]
    if len(x) < 2:
        return None
    order = np.argsort(x)
    grid = np.arange(380.0, 781.0, 5.0)
    values = np.interp(grid, x[order], y[order], left=0, right=0)
    if values.max() <= 0:
        return None
    cmfs = colour.MSDS_CMFS["CIE 1931 2 Degree Standard Observer"].copy().align(
        colour.SpectralShape(380, 780, 5))
    xyz = trapezoid(values[:, None] * cmfs.values, grid, axis=0)
    if xyz[1] <= 0:
        return None
    rgb = colour.XYZ_to_sRGB(xyz / xyz[1])
    rgb = np.maximum(rgb, 0)
    rgb /= max(float(rgb.max()), 1e-12)
    return "#" + "".join(f"{int(round(v * 255)):02x}" for v in rgb)


def emission_weighted_susceptibility(spectrum, breakdown, wavelength=True):
    """Mean chi at each spectral coordinate, weighted by broadened emission.

    Every geometry contributes its NEMO radiative strength times its normalized
    Gaussian line shape. The wavelength Jacobian cancels in the weighted mean.
    Chunking limits temporary allocations; no geometry sampling is used.
    """
    transitions = [c for c in breakdown if c.endswith("->S0")]
    if len(transitions) != 1:
        raise ValueError("Select an emission spectrum with one radiative transition to S0.")
    transition = transitions[0]
    chi_col = "chi_" + transition.split("->")[0].lower()
    required = ["eng", "sigma", chi_col, transition]
    if not all(c in breakdown for c in required):
        raise ValueError("Emission breakdown lacks energies, widths, or susceptibilities.")
    values = breakdown[required].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, 1] <= 0).any() or (values[:, 3] < 0).any():
        raise ValueError("Emission weights must be finite and nonnegative, with positive widths.")
    energy = spectrum.Energy.to_numpy(dtype=float)
    energy = energy[np.isfinite(energy) & (energy > 0)]
    numerator, denominator = np.zeros(len(energy)), np.zeros(len(energy))
    for start in range(0, len(values), 128):
        center, width, chi, rate = values[start:start+128].T
        weight = (rate / width)[:, None] * np.exp(-.5*((energy[None, :]-center[:, None])/width[:, None])**2)
        denominator += weight.sum(axis=0)
        numerator += (weight * chi[:, None]).sum(axis=0)
    density = denominator * (energy**2 / HC if wavelength else 1.)
    mean = np.divide(numerator, denominator, out=np.full(len(energy), np.nan), where=denominator > 0)
    # Do not report means in negligible tails where there is effectively no light.
    meaningful = (density > 0) & (density >= .001*density.max()) if len(density) else np.array([], dtype=bool)
    mean[~meaningful] = np.nan
    return pd.DataFrame({"Wavelength (nm)" if wavelength else "Energy (eV)": HC/energy if wavelength else energy,
                         "Weighted χ (eV)": mean}).sort_values(
                             "Wavelength (nm)" if wavelength else "Energy (eV)").reset_index(drop=True)


def _format_rate_components(rate, error_rate):
    """Uncertainty-aware rounding supplied for the dashboard rate table."""
    if not np.isfinite(rate) or rate <= 1e-99:
        return "0", "0", 0
    exp = int(np.floor(np.log10(rate)))
    r = rate / 10 ** exp
    if not np.isfinite(error_rate) or error_rate <= 0:
        decimals = max(0, 1 - int(np.floor(np.log10(r))))
        return f"{r:.{decimals}f}", "0", exp
    e = error_rate / 10 ** exp
    order = int(np.floor(np.log10(e)))
    digits = 2 if e / 10 ** order < 3 or e / r > .5 else 1
    decimals = max(0, -order + digits - 1)
    if decimals == 0:
        decimals = 1
    return f"{r:.{decimals}f}", f"{e:.{decimals}f}", exp


def format_number(rate, error_rate, unit="s^-1"):
    rate, error, exponent = _format_rate_components(rate, error_rate)
    if exponent:
        return f"({rate} ± {error}) x 10^{exponent} {unit}".strip()
    return f"{rate} ± {error} {unit}".strip()


def visible_rates(rates, cutoff):
    """Display filter shared by the diagram and table; never alter kinetics."""
    return rates.loc[np.isfinite(rates.Rate) & (rates.Rate > 0)
                     & np.isfinite(rates.Prob) & (rates.Prob.round(2) > 0)
                     & (rates.Prob >= cutoff)].copy()


def emission_visibility(wavelength, intensity):
    """Report full-spectrum location before normalizing a visible tail to RGB."""
    x, y = np.asarray(wavelength, float), np.asarray(intensity, float)
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y >= 0)
    x, y = x[keep], y[keep]
    order = np.argsort(x)
    x, y = x[order], y[order]
    if len(x) < 2 or y.max() <= 0:
        return dict(color=None, band="No emission", peak_nm=None, visible_fraction=0.)
    peak = float(x[np.argmax(y)])
    total = trapezoid(y, x)
    grid = np.unique(np.r_[380., x[(x > 380) & (x < 780)], 780.])
    visible = trapezoid(np.interp(grid, x, y, left=0., right=0.), grid)
    fraction = float(np.clip(visible/total, 0, 1)) if total > 0 else 0.
    band = "Ultraviolet" if peak < 380 else "Infrared" if peak > 780 else "Visible"
    # A neutral vial explicitly represents an out-of-band dominant peak.
    color = spectrum_color(x, y) if band == "Visible" and fraction >= .01 else None
    return dict(color=color, band=band, peak_nm=peak, visible_fraction=fraction)


def forster_radius(absorption, emission, rate, rate_error, kappa2):
    """Notebook overlap expression (Å); zero-safe first-order uncertainty."""
    a = absorption.sort_values("Energy")
    d = emission.sort_values("Energy")
    low = max(a.Energy.min(), d.Energy.min(), 1e-9)
    high = min(a.Energy.max(), d.Energy.max())
    if high <= low or rate <= 0 or kappa2 == 0:
        return 0., 0.
    x = np.linspace(low, high, 1000)
    ya = np.interp(x, a.Energy, a.Total)
    yd = np.interp(x, d.Energy, d.Diffrate)
    ea = np.interp(x, a.Energy, a.Error)
    ed = np.interp(x, d.Energy, d.Error)
    overlap = trapezoid(ya * yd / x**4, x)
    if overlap <= 0:
        return 0., 0.
    uncertainty = np.sqrt(trapezoid(((ea * yd)**2 + (ed * ya)**2) / x**8, x))
    const = 6.582119569e-16**3 * 9 * (299792458e10)**4 * kappa2 / (8 * np.pi * rate)
    radius = (const * overlap)**(1 / 6)
    error = radius / 6 * np.hypot(uncertainty / overlap, rate_error / rate)
    return float(radius), float(error)


def example_uploads():
    """Small deterministic, synthetic twocalc inputs, never experimental data."""
    rng = np.random.default_rng(28)
    uploads, names = [], []
    for name, shift in [("Aurora", 0.0), ("Solstice", -0.42)]:
        for initial in ["S0", "S1", "T1"]:
            n = 48
            data = {"ensemble": [initial] * n, "geometry": np.arange(1, n + 1),
                    "kbT": np.full(n, 0.02585), "gamma_s0": np.full(n, 0.04)}
            for spin, base in [("s", 2.75), ("t", 2.48)]:
                for j in range(1, 4):
                    state = f"{spin}{j}"
                    data["e_" + state] = rng.normal(base + shift + (j - 1) * 0.55, .07, n)
                    data["chi_" + state] = rng.uniform(.08, .18, n)
                    data["gamma_" + state] = rng.uniform(.02, .06, n)
                    for axis, value in zip("xyz", (1., j*.2, float(spin == "s"))):
                        data[f"dmu_{state}_{axis}"] = np.full(n, value)
                    if initial.lower().startswith(spin):
                        if initial != "S0":
                            data["osce_" + state] = np.full(n, .18 if spin == "s" else 1e-5)
                        if j > int(initial[1:]):
                            data["osc_" + state] = rng.uniform(.1, .3, n)
            if initial != "S0":
                spin, other = ("s", "t") if initial[0] == "S" else ("t", "s")
                for i in range(1, 4):
                    if spin == "t":
                        data[f"soc_t{i}_s0"] = np.full(n, 2e-5)
                    for j in range(1, 4):
                        data[f"soc_{spin}{i}_{other}{j}"] = rng.uniform(.0001, .0003, n)
            content = pd.DataFrame(data).to_csv(index=False).encode()
            uploads.append(validate_upload(f"{name}_{initial}.lx", content))
            names.append(name)
    return uploads, names
