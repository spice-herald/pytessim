"""
Energy-spectrum samplers for pytessim trace generation.

Every simulated population (the physics signal and each LEE population)
picks one spectrum ``type`` from SPECTRUM_TYPES and supplies its
per-type parameters:

==========  ==============================================================
type        parameters
==========  ==============================================================
power_law   energy_min_ev, energy_max_ev, power_law_index (dN/dE ~ E^-alpha)
mono        energy_ev (delta function)
flat        energy_min_ev, energy_max_ev (uniform)
exponential energy_min_ev, energy_max_ev, scale_ev (dN/dE ~ exp(-E/scale),
            truncated to the window)
custom      file (HeRM-style two-column text: energy [eV], rate)
wimp        mass_gev, sigma_cm2, target, energy_min_ev, energy_max_ev
==========  ==============================================================

Energies are sampled in eV. ``custom`` follows the HeRM convention
(``simulate_spectrum.py``): the cumulative sum of the rate column is used
as the CDF and energies are drawn by inverse interpolation. ``wimp``
reimplements the HeRM standard-halo-model calculation
(``HeRM/core/WIMP_Generation.py``) natively — same constants and velocity
integral, target-parameterized — returning events/kg/day/eV (HeRM's
per-keV rate x 1e-3).
"""

from pytessim.core.tracegen import _validate_finite_number, sample_bounded_power_law

import numpy as np
from scipy.special import erf


SPECTRUM_TYPES = ('power_law', 'mono', 'flat', 'exponential', 'custom', 'wimp')

# Parameters accepted by each spectrum type. YAML may carry parameters of
# other types (they are ignored for the active type); truly unknown keys
# are rejected by make_sampler.
SPECTRUM_PARAMS = {
    'power_law': ('energy_min_ev', 'energy_max_ev', 'power_law_index'),
    'mono': ('energy_ev',),
    'flat': ('energy_min_ev', 'energy_max_ev'),
    'exponential': ('energy_min_ev', 'energy_max_ev', 'scale_ev'),
    'custom': ('file',),
    'wimp': ('mass_gev', 'sigma_cm2', 'target', 'energy_min_ev', 'energy_max_ev'),
}


def _validate_size(size):
    if (not isinstance(size, (int, np.integer)) or isinstance(size, bool)
            or size < 0):
        raise ValueError('size must be a nonnegative integer')
    return int(size)


def _validate_window(energy_min_ev, energy_max_ev):
    energy_min_ev = _validate_finite_number(
        'energy_min_ev', energy_min_ev, strictly_positive=True
    )
    energy_max_ev = _validate_finite_number('energy_max_ev', energy_max_ev)
    if energy_max_ev <= energy_min_ev:
        raise ValueError('energy_max_ev must be greater than energy_min_ev')
    return energy_min_ev, energy_max_ev


def sample_mono(rng, size, energy_ev):
    """Sample the delta-function spectrum at one energy in eV."""
    energy = _validate_finite_number('energy_ev', energy_ev,
                                     strictly_positive=True)
    return np.full(_validate_size(size), energy)


def sample_flat(rng, size, energy_min_ev, energy_max_ev):
    """Sample uniformly in [energy_min_ev, energy_max_ev]."""
    energy_min_ev, energy_max_ev = _validate_window(
        energy_min_ev, energy_max_ev
    )
    return rng.uniform(energy_min_ev, energy_max_ev, size=_validate_size(size))


def sample_exponential(rng, size, energy_min_ev, energy_max_ev, scale_ev):
    """
    Sample a truncated exponential dN/dE ~ exp(-E/scale_ev) on
    [energy_min_ev, energy_max_ev] by inverse CDF:

        E = Emin - tau * ln(1 - u * (1 - exp(-(Emax - Emin) / tau)))
    """
    energy_min_ev, energy_max_ev = _validate_window(
        energy_min_ev, energy_max_ev
    )
    scale = _validate_finite_number('scale_ev', scale_ev, strictly_positive=True)
    uniform = rng.random(_validate_size(size))
    one_minus = 1.0 - uniform * (-np.expm1(
        -(energy_max_ev - energy_min_ev) / scale
    ))
    return energy_min_ev - scale * np.log(one_minus)


def sample_power_law(rng, size, energy_min_ev, energy_max_ev, power_law_index):
    """
    Sample a bounded power law dN/dE ~ E^-power_law_index on
    [energy_min_ev, energy_max_ev] (inverse CDF; see
    pytessim.core.tracegen.sample_bounded_power_law).
    """
    return sample_bounded_power_law(
        rng, size, energy_min_ev, energy_max_ev, power_law_index
    )


def load_custom_spectrum(path):
    """
    Load a HeRM-convention two-column custom spectrum file.

    Columns: energy [eV] (strictly ascending), differential rate
    [events/kg/day/eV].

    Returns
    -------
    energies : np.ndarray of float64 [eV]
    rates : np.ndarray of float64 [events/kg/day/eV]
    """
    try:
        data = np.loadtxt(path, ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f'could not read custom spectrum file {str(path)!r}: {exc}'
        ) from exc
    if data.shape[1] != 2:
        raise ValueError(
            f'custom spectrum file {str(path)!r} must have exactly two '
            f'columns (energy [eV], rate), got {data.shape[1]}'
        )
    if data.shape[0] < 2:
        raise ValueError(
            f'custom spectrum file {str(path)!r} must contain at least two rows'
        )
    if not np.all(np.isfinite(data)):
        raise ValueError(
            f'custom spectrum file {str(path)!r} must contain only finite values'
        )
    energies = data[:, 0]
    rates = data[:, 1]
    if np.any(rates < 0):
        raise ValueError(
            f'custom spectrum file {str(path)!r} must have nonnegative rates'
        )
    if not np.all(np.diff(energies) > 0):
        raise ValueError(
            f'custom spectrum file {str(path)!r} energies must be strictly '
            f'ascending'
        )
    return energies, rates


def sample_custom(rng, size, energies, rates):
    """
    Sample a loaded custom spectrum through its CDF (HeRM convention):
    ``np.interp(u, cumsum(rates)/cumsum(rates)[-1], energies)``.
    """
    energies = np.asarray(energies, dtype=np.float64)
    rates = np.asarray(rates, dtype=np.float64)
    cdf = np.cumsum(rates)
    if cdf.size == 0 or cdf[-1] <= 0:
        raise ValueError('custom spectrum has zero total rate')
    cdf = cdf / cdf[-1]
    return np.interp(rng.random(_validate_size(size)), cdf, energies)


def custom_total_rate_kg_day(energies, rates):
    """Total rate of a custom spectrum [events/kg/day] (trapezoid integral)."""
    energies = np.asarray(energies, dtype=np.float64)
    rates = np.asarray(rates, dtype=np.float64)
    if energies.size < 2:
        raise ValueError('custom spectrum needs at least two rows to integrate')
    return float(np.trapz(rates, energies))


# ---------------------------------------------------------------------------
# WIMP spectrum (standard halo model, ported from HeRM)
# ---------------------------------------------------------------------------

# HeRM/core/WIMP_Generation.py constants, kept identical.
V_SUN = 250.2            # lab velocity, km/s (arXiv:2105.00599)
V_WIMP = 238.0           # peak WIMP velocity, km/s
V_ESCAPE = 544.0         # escape velocity, km/s (Smith et al., RAVE)
RHO_0 = 0.3              # local DM density, GeV/cm^3
M_N = 0.9395654          # nucleon mass, GeV
N_AVOGADRO = 6.0221409e23
C_CM_S = 2.99792458e10   # speed of light, cm/s
GEV_PER_AMU = 0.9315
SECONDS_PER_DAY = 60.0 * 60.0 * 24.0
KEV_PER_GEV = 1.0e6
CM_PER_KM = 1.0e5

# Compound targets: molar mass [g/mol] and isotope tuples
# (name, Z, A, atoms_per_formula_unit, natural_abundance).
TARGETS = {
    'Si': {
        'molar_mass_g_per_mol': 28.0855,
        'isotopes': [
            ('Si-28', 14, 28, 1.0, 0.9223),
            ('Si-29', 14, 29, 1.0, 0.0467),
            ('Si-30', 14, 30, 1.0, 0.0310),
        ],
    },
    # Natural oxygen is treated as pure O-16 (99.76% abundant).
    'Al2O3': {
        'molar_mass_g_per_mol': 101.9613,
        'isotopes': [
            ('Al-27', 13, 27, 2.0, 1.0),
            ('O-16', 8, 16, 3.0, 1.0),
        ],
    },
}

# Single-isotope targets 'Element-A' (pure isotope, molar mass = A g/mol).
_SINGLE_ISOTOPE_Z = {
    'Si-28': 14,
    'Si-29': 14,
    'Si-30': 14,
    'Al-27': 13,
    'O-16': 8,
    'He-4': 2,
}


def _resolve_target(target):
    """
    Resolve a target name to (molar_mass_g_per_mol, isotopes) where
    isotopes is a list of (name, Z, A, atoms_per_fu, abundance) tuples.
    """
    if not isinstance(target, str):
        raise ValueError('WIMP target must be a string')
    if target in TARGETS:
        entry = TARGETS[target]
        return entry['molar_mass_g_per_mol'], list(entry['isotopes'])
    if target in _SINGLE_ISOTOPE_Z:
        mass_number = int(target.split('-')[1])
        return float(mass_number), [
            (target, _SINGLE_ISOTOPE_Z[target], mass_number, 1.0, 1.0)
        ]
    valid = sorted(TARGETS) + sorted(_SINGLE_ISOTOPE_Z)
    raise ValueError(
        f'unknown WIMP target {target!r}; valid targets: ' + ', '.join(valid)
    )


def _isotope_dR_dE(energy_ev, mass_gev, sigma_cm2, Z, A, n_target):
    """
    Differential WIMP rate for one isotope [events/kg/day/eV].

    Port of HeRM's WIMP_dRate (identical constants, velocity integral and
    Helm form factor; target-parameterized), converted from HeRM's
    per-keV output to per-eV by x 1e-3. ``n_target`` is the number of
    target nuclei of this isotope per kg of detector material.
    """
    energy = np.asarray(energy_ev, dtype=np.float64)
    m_chi = mass_gev                     # [GeV]
    ER = energy * 1e-9                   # eV -> GeV (HeRM: /1000, /keVperGeV)

    M_T = A * GEV_PER_AMU
    mu_ND = m_chi * M_N / (m_chi + M_N)  # WIMP-nucleon reduced mass
    mu_TD = m_chi * M_T / (m_chi + M_T)  # WIMP-nucleus reduced mass

    v_0 = V_WIMP * CM_PER_KM             # velocities in cm/s
    v_esc = V_ESCAPE * CM_PER_KM
    v_e = V_SUN * CM_PER_KM

    # Minimum WIMP velocity reaching recoil energy ER (delta = 0).
    v_min = C_CM_S * ((M_T * ER) / mu_TD) / (np.sqrt(2.0) * np.sqrt(M_T * ER))

    x_min = v_min / v_0
    x_e = v_e / v_0
    x_esc = v_esc / v_0

    # Velocity integral normalization N and piecewise zeta. HeRM evaluates
    # the cases sequentially with later cases overwriting earlier ones;
    # np.where applied in the same order reproduces that exactly.
    sqrt_pi = np.sqrt(np.pi)
    norm_n = (sqrt_pi * sqrt_pi * sqrt_pi * v_0 * v_0 * v_0) * (
        erf(x_esc)
        - (4.0 / sqrt_pi) * np.exp(-x_esc * x_esc)
        * (x_esc / 2.0 + x_esc * x_esc * x_esc / 3.0)
    )
    zeta_prefactor = (sqrt_pi * sqrt_pi * sqrt_pi * v_0 * v_0) / (2.0 * norm_n * x_e)

    zeta = np.zeros_like(ER)
    zeta = np.where(
        (x_e + x_min) < x_esc,
        zeta_prefactor * (
            erf(x_min + x_e) - erf(x_min - x_e)
            - (4.0 * x_e / sqrt_pi) * np.exp(-x_esc * x_esc)
            * (1.0 + (x_esc * x_esc - x_e * x_e / 3.0 - x_min * x_min))
        ),
        zeta,
    )
    zeta = np.where(
        (x_min > np.abs(x_esc - x_e)) & ((x_e + x_esc) > x_min),
        zeta_prefactor * (
            erf(x_esc) + erf(x_e - x_min)
            - (2.0 / sqrt_pi) * np.exp(-x_esc * x_esc)
            * (x_esc + x_e - x_min
               - (1.0 / 3.0) * (x_e - 2.0 * x_esc - x_min)
               * (x_esc + x_e - x_min) * (x_esc + x_e - x_min))
        ),
        zeta,
    )
    zeta = np.where(x_e > (x_min + x_esc), 1.0 / (x_e * v_0), zeta)
    zeta = np.where((x_e + x_esc) < x_min, 0.0, zeta)

    # Helm form factor (Lewin & Smith).
    a_fm = 0.52
    c_fm = 1.23 * A ** (1.0 / 3.0) - 0.60
    s_fm = 0.9
    r_n = np.sqrt(c_fm * c_fm + (7.0 / 3.0) * np.pi * np.pi * a_fm * a_fm
                  - 5.0 * s_fm * s_fm)
    q = 6.92 * np.sqrt(A * ER)           # fm^-1 (ER in GeV)
    with np.errstate(divide='ignore', invalid='ignore'):
        form_factor = 3.0 * np.exp(-0.5 * q * q * s_fm * s_fm) * (
            np.sin(q * r_n) - q * r_n * np.cos(q * r_n)
        ) / (q * r_n) ** 3
    form_factor = np.where(q * r_n > 0.0, form_factor, 1.0)

    # Spin-independent coupling (fp = fn = 1): (Z*fp + (A-Z)*fn)^2 / fn^2.
    coupling = (Z + (A - Z)) ** 2

    d_spec = 0.5 * C_CM_S * C_CM_S * n_target * (RHO_0 / m_chi) * (
        M_T * sigma_cm2 / (mu_ND * mu_ND)
    )
    d_spec *= coupling * zeta * form_factor * form_factor
    d_spec *= SECONDS_PER_DAY / KEV_PER_GEV
    # HeRM's dSpec is per keV; convert to per eV.
    return d_spec * 1e-3


class WIMPSpectrum:
    """
    Standard-halo-model WIMP recoil spectrum for a chosen target.

    Parameters
    ----------
    mass_gev : float
        WIMP mass [GeV].
    sigma_cm2 : float
        Spin-independent nucleon cross section [cm^2] (HeRM's 1 pb
        reference is 1e-36 cm^2).
    target : str
        'Si', 'Al2O3', or a single isotope such as 'Si-28' or 'He-4'
        (see TARGETS).
    energy_min_ev, energy_max_ev : float
        Recoil-energy window [eV]; 0 < min < max.
    n_grid : int
        Number of log-spaced grid points used for inverse-CDF sampling.

    dR_dE(E) returns events/kg/day/eV. Rates are per kg of detector
    material (compound molar mass accounted for per isotope).
    """

    def __init__(self, mass_gev, sigma_cm2, target, energy_min_ev,
                 energy_max_ev, n_grid=4000):
        self.mass_gev = _validate_finite_number(
            'mass_gev', mass_gev, strictly_positive=True
        )
        self.sigma_cm2 = _validate_finite_number(
            'sigma_cm2', sigma_cm2, strictly_positive=True
        )
        self.target = target
        self.molar_mass_g_per_mol, isotopes = _resolve_target(target)
        self.energy_min_ev, self.energy_max_ev = _validate_window(
            energy_min_ev, energy_max_ev
        )
        if (not isinstance(n_grid, (int, np.integer)) or isinstance(n_grid, bool)
                or n_grid < 2):
            raise ValueError('n_grid must be an integer >= 2')

        # Target nuclei per kg of material for each isotope.
        self._isotopes = []
        for name, Z, A, atoms_per_fu, abundance in isotopes:
            n_target = atoms_per_fu * abundance * N_AVOGADRO * 1000.0 / (
                self.molar_mass_g_per_mol
            )
            self._isotopes.append((name, Z, A, n_target))

        self._grid = np.geomspace(
            self.energy_min_ev, self.energy_max_ev, int(n_grid)
        )
        d_rate = self.dR_dE(self._grid)
        cdf = np.concatenate(([0.0], np.cumsum(
            0.5 * (d_rate[1:] + d_rate[:-1]) * np.diff(self._grid)
        )))
        total_rate = float(cdf[-1])
        if not np.isfinite(total_rate) or total_rate <= 0.0:
            raise ValueError(
                f'WIMP spectrum has zero total rate for mass '
                f'{self.mass_gev:g} GeV, sigma {self.sigma_cm2:g} cm^2, '
                f'target {target!r} on '
                f'[{self.energy_min_ev:g}, {self.energy_max_ev:g}] eV: the '
                f'recoil window does not overlap the physical spectrum '
                f'(maximum recoil energy is below the window; lower '
                f'energy_min_ev or increase the WIMP mass)'
            )
        self._total_rate_kg_day = total_rate
        self._cdf = cdf / total_rate

    @property
    def total_rate_kg_day(self):
        """Integrated rate over the energy window [events/kg/day]."""
        return self._total_rate_kg_day

    @property
    def isotopes(self):
        """Resolved isotope list of (name, Z, A, nuclei_per_kg)."""
        return list(self._isotopes)

    def dR_dE(self, energy_ev):
        """
        Differential rate [events/kg/day/eV] at one or more recoil
        energies (eV, all > 0). Vectorized over the input.
        """
        energy = np.asarray(energy_ev, dtype=np.float64)
        scalar_input = energy.ndim == 0
        energy = np.atleast_1d(energy)
        if energy.size and np.any(energy <= 0):
            raise ValueError('WIMP recoil energies must be positive')
        total = np.zeros_like(energy)
        for name, Z, A, n_target in self._isotopes:
            total += _isotope_dR_dE(
                energy, self.mass_gev, self.sigma_cm2, Z, A, n_target
            )
        if scalar_input:
            return float(total[0])
        return total

    def sample(self, rng, size):
        """
        Draw recoil energies [eV] by inverse-CDF interpolation on the
        log-spaced grid.
        """
        return np.interp(
            rng.random(_validate_size(size)), self._cdf, self._grid
        )


def make_sampler(spec, population_label):
    """
    Validate one spectrum definition and build its sampler.

    Parameters
    ----------
    spec : dict
        Spectrum definition with a 'type' key from SPECTRUM_TYPES plus its
        per-type parameters (see SPECTRUM_PARAMS). Parameters belonging to
        other spectrum types are ignored; unknown keys raise.
    population_label : str
        Human-readable population name used in error messages, e.g.
        'signal' or 'lee_populations.singles.channel_00'.

    Returns
    -------
    sampler : callable
        ``sampler(rng, size) -> np.ndarray`` of energies in eV.
    total_rate_kg_day : float or None
        Physics rate per kg-day for 'wimp' and 'custom' spectra (used to
        derive rate_hz from exposure); None for the analytic types.
    """
    label = str(population_label)
    if not isinstance(spec, dict):
        raise ValueError(f'{label}: spectrum must be a mapping')
    spectrum_type = spec.get('type')
    if spectrum_type not in SPECTRUM_TYPES:
        raise ValueError(
            f'{label}: spectrum.type must be one of {SPECTRUM_TYPES}, '
            f'got {spectrum_type!r}'
        )
    known_keys = {'type'}
    for params in SPECTRUM_PARAMS.values():
        known_keys.update(params)
    unknown = set(spec) - known_keys
    if unknown:
        raise ValueError(
            f'{label}: unknown spectrum parameter(s): '
            + ', '.join(sorted(str(key) for key in unknown))
        )

    def required(name, strictly_positive=False):
        if spec.get(name) is None:
            raise ValueError(
                f'{label}: spectrum type {spectrum_type!r} requires '
                f'parameter {name!r}'
            )
        return _validate_finite_number(
            f'{label}: spectrum.{name}', spec[name],
            strictly_positive=strictly_positive,
        )

    if spectrum_type == 'power_law':
        energy_min = required('energy_min_ev', strictly_positive=True)
        energy_max = required('energy_max_ev')
        power_law_index = required('power_law_index')
        if energy_max <= energy_min:
            raise ValueError(
                f'{label}: spectrum.energy_max_ev must be greater than '
                f'spectrum.energy_min_ev'
            )

        def sampler(rng, size):
            return sample_power_law(
                rng, size, energy_min, energy_max, power_law_index
            )

        return sampler, None

    if spectrum_type == 'mono':
        energy = required('energy_ev', strictly_positive=True)

        def sampler(rng, size):
            return sample_mono(rng, size, energy)

        return sampler, None

    if spectrum_type == 'flat':
        energy_min = required('energy_min_ev', strictly_positive=True)
        energy_max = required('energy_max_ev')
        if energy_max <= energy_min:
            raise ValueError(
                f'{label}: spectrum.energy_max_ev must be greater than '
                f'spectrum.energy_min_ev'
            )

        def sampler(rng, size):
            return sample_flat(rng, size, energy_min, energy_max)

        return sampler, None

    if spectrum_type == 'exponential':
        energy_min = required('energy_min_ev', strictly_positive=True)
        energy_max = required('energy_max_ev')
        scale = required('scale_ev', strictly_positive=True)
        if energy_max <= energy_min:
            raise ValueError(
                f'{label}: spectrum.energy_max_ev must be greater than '
                f'spectrum.energy_min_ev'
            )

        def sampler(rng, size):
            return sample_exponential(
                rng, size, energy_min, energy_max, scale
            )

        return sampler, None

    if spectrum_type == 'custom':
        path = spec.get('file')
        if not path or not isinstance(path, str):
            raise ValueError(
                f'{label}: spectrum type {spectrum_type!r} requires '
                f'parameter \'file\''
            )
        energies, rates = load_custom_spectrum(path)

        def sampler(rng, size):
            return sample_custom(rng, size, energies, rates)

        return sampler, custom_total_rate_kg_day(energies, rates)

    # spectrum_type == 'wimp'
    mass = required('mass_gev', strictly_positive=True)
    sigma = required('sigma_cm2', strictly_positive=True)
    window_min = required('energy_min_ev', strictly_positive=True)
    window_max = required('energy_max_ev')
    if window_max <= window_min:
        raise ValueError(
            f'{label}: spectrum.energy_max_ev must be greater than '
            f'spectrum.energy_min_ev'
        )
    target = spec.get('target')
    if target is None:
        raise ValueError(
            f'{label}: spectrum type {spectrum_type!r} requires '
            f'parameter \'target\''
        )
    spectrum = WIMPSpectrum(mass, sigma, target, window_min, window_max)

    def sampler(rng, size):
        return spectrum.sample(rng, size)

    return sampler, spectrum.total_rate_kg_day
