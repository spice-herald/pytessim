"""
Scintillation light transport for GaAs + photon-detector (PPD) devices.

Model (per signal event of true energy E at position r inside the GaAs):
  1. N_emit ~ Poisson(light_yield_per_kev * E / 1000) photons, isotropic.
  2. Each photon escapes the crystal with probability
     ``extraction_efficiency`` (GaAs n~3.5 traps most light by total
     internal reflection); trapped photons are reabsorbed in the GaAs.
  3. Escaped photons travel isotropically from r. A PPD (rectangle
     parallel to the GaAs faces, at ``gap_mm`` above the top face or below
     the bottom face) is hit with probability Omega_k(r) / 4pi, computed
     exactly for a point and an axis-aligned rectangle.
  4. A hit photon is absorbed with probability ``absorption_efficiency``.
  5. Photon energies are sampled from the GaAs emission spectrum.

Energy bookkeeping: GaAs phonon energy = E - sum(escaped photon energies);
PPD k energy = sum(absorbed photon energies on k). Photons that escape but
miss or reflect off a PPD are lost.
"""

import json

import numpy as np

from pytessim.core.tracegen import _TruthTableWriter, _validate_finite_number

HC_EV_NM = 1239.84198
PPD_SIDES = ('top', 'bottom')


class PhotonSpectrum:
    """
    GaAs emission spectrum. YAML forms:

      {type: lines, lines: [{energy_ev|wavelength_nm, sigma_ev, weight}, ...]}
      {type: file, file: path, units: 'eV'|'nm'}   # two columns: x, intensity

    For files the intensity is per unit of the file's x-axis; it is sampled
    via a piecewise-linear CDF on that axis, then converted to eV.
    """

    def __init__(self, spec):
        if not isinstance(spec, dict):
            raise ValueError('scintillation.photon_spectrum must be a mapping')
        kind = spec.get('type')
        self.spec = dict(spec)
        if kind == 'lines':
            lines = spec.get('lines')
            if not lines:
                raise ValueError('photon_spectrum.lines must be a non-empty list')
            centers, sigmas, weights = [], [], []
            for i, line in enumerate(lines):
                label = f'photon_spectrum.lines[{i}]'
                if ('energy_ev' in line) == ('wavelength_nm' in line):
                    raise ValueError(
                        f'{label}: give exactly one of energy_ev or wavelength_nm')
                if 'energy_ev' in line:
                    center = _validate_finite_number(
                        f'{label}.energy_ev', line['energy_ev'], True)
                else:
                    center = HC_EV_NM / _validate_finite_number(
                        f'{label}.wavelength_nm', line['wavelength_nm'], True)
                sigma = _validate_finite_number(
                    f'{label}.sigma_ev', line.get('sigma_ev', 0.0))
                weight = _validate_finite_number(
                    f'{label}.weight', line.get('weight', 1.0), True)
                if sigma < 0:
                    raise ValueError(f'{label}.sigma_ev must be >= 0')
                centers.append(center)
                sigmas.append(sigma)
                weights.append(weight)
            self._kind = 'lines'
            self._centers = np.array(centers)
            self._sigmas = np.array(sigmas)
            self._probs = np.array(weights) / np.sum(weights)
            self.mean_energy_ev = float(np.sum(self._probs * self._centers))
        elif kind == 'file':
            path = spec.get('file')
            units = spec.get('units', 'eV')
            if units not in ('eV', 'nm'):
                raise ValueError("photon_spectrum.units must be 'eV' or 'nm'")
            data = np.loadtxt(path, comments='#', ndmin=2)
            if data.shape[1] < 2 or data.shape[0] < 2:
                raise ValueError(f'{path}: need >= 2 rows of two columns')
            order = np.argsort(data[:, 0])
            x, y = data[order, 0], data[order, 1]
            if np.any(y < 0) or np.any(x <= 0) or not np.all(np.isfinite(data)):
                raise ValueError(f'{path}: x must be > 0 and intensity >= 0')
            seg = 0.5 * (y[1:] + y[:-1]) * np.diff(x)
            if np.sum(seg) <= 0:
                raise ValueError(f'{path}: spectrum integrates to zero')
            self._kind = 'file'
            self._x, self._y, self._units = x, y, units
            self._cdf = np.concatenate([[0.0], np.cumsum(seg)]) / np.sum(seg)
            # mean photon energy from a dense resample
            samples = self.sample(np.random.default_rng(0), 200000)
            self.mean_energy_ev = float(np.mean(samples))
        else:
            raise ValueError(
                "scintillation.photon_spectrum.type must be 'lines' or 'file'")

    def sample(self, rng, size):
        size = int(size)
        if size == 0:
            return np.empty(0)
        if self._kind == 'lines':
            idx = rng.choice(len(self._centers), size=size, p=self._probs)
            energies = rng.normal(self._centers[idx], self._sigmas[idx])
            return np.clip(energies, 1e-3, None)
        # inverse CDF with linear density inside each bin
        u = rng.random(size)
        k = np.clip(np.searchsorted(self._cdf, u, side='right') - 1,
                    0, len(self._x) - 2)
        x0, x1 = self._x[k], self._x[k + 1]
        y0, y1 = self._y[k], self._y[k + 1]
        area = (self._cdf[k + 1] - self._cdf[k])
        frac = np.where(area > 0, (u - self._cdf[k]) / np.where(area > 0, area, 1), 0.0)
        # solve for t in [0,1]: (y0 t + (y1-y0) t^2/2) / ((y0+y1)/2) = frac
        a = 0.5 * (y1 - y0)
        b = y0
        c = -frac * 0.5 * (y0 + y1)
        with np.errstate(divide='ignore', invalid='ignore'):
            t_quad = (-b + np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
        t_lin = np.where(b > 0, -c / np.where(b > 0, b, 1), frac)
        t = np.where(np.abs(a) > 1e-12 * np.maximum(np.abs(b), 1e-300),
                     t_quad, t_lin)
        x = x0 + np.clip(t, 0, 1) * (x1 - x0)
        return HC_EV_NM / x if self._units == 'nm' else x


def rectangle_solid_angle(points, x_bounds, y_bounds, plane_z):
    """
    Exact solid angle [sr] subtended at each point (N, 3) by the rectangle
    x in x_bounds, y in y_bounds lying in the plane z = plane_z.
    """
    points = np.atleast_2d(np.asarray(points, dtype=np.float64))
    d = np.abs(plane_z - points[:, 2])
    if np.any(d <= 0):
        raise ValueError('point lies in the PPD plane')

    def corner(x, y):
        return np.arctan(x * y / (d * np.sqrt(x * x + y * y + d * d)))

    x1 = x_bounds[0] - points[:, 0]
    x2 = x_bounds[1] - points[:, 0]
    y1 = y_bounds[0] - points[:, 1]
    y2 = y_bounds[1] - points[:, 1]
    return corner(x2, y2) - corner(x1, y2) - corner(x2, y1) + corner(x1, y1)


class ScintillationModel:
    """Resolved scintillation + PPD geometry; see module docstring."""

    YAML_FIELDS = {'light_yield_per_kev', 'extraction_efficiency',
                   'photon_spectrum', 'seed'}

    def __init__(self, section, gaas_size_xyz_mm, ppds):
        """
        section : the YAML ``scintillation:`` mapping
        gaas_size_xyz_mm : GaAs cuboid size (centered at the origin)
        ppds : list of dicts with keys 'side', 'size_x_mm', 'size_y_mm',
               'gap_mm', 'offset_x_mm', 'offset_y_mm', 'absorption_efficiency'
        """
        if not isinstance(section, dict):
            raise ValueError("'scintillation' section must be a mapping")
        unknown = set(section) - self.YAML_FIELDS
        if unknown:
            raise ValueError('Unknown scintillation parameter(s): '
                             + ', '.join(sorted(unknown)))
        self.light_yield_per_kev = _validate_finite_number(
            'scintillation.light_yield_per_kev',
            section.get('light_yield_per_kev'))
        if self.light_yield_per_kev < 0:
            raise ValueError('scintillation.light_yield_per_kev must be >= 0')
        self.extraction_efficiency = _validate_finite_number(
            'scintillation.extraction_efficiency',
            section.get('extraction_efficiency', 1.0))
        if not 0 <= self.extraction_efficiency <= 1:
            raise ValueError('scintillation.extraction_efficiency must be in [0, 1]')
        self.spectrum = PhotonSpectrum(section.get('photon_spectrum'))
        seed = section.get('seed')
        self.seed = None if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)

        half_z = gaas_size_xyz_mm[2] / 2.0
        self.ppds = []
        for ppd in ppds:
            sign = 1.0 if ppd['side'] == 'top' else -1.0
            cx, cy = ppd['offset_x_mm'], ppd['offset_y_mm']
            self.ppds.append(dict(
                ppd,
                plane_z=sign * (half_z + ppd['gap_mm']),
                x_bounds=(cx - ppd['size_x_mm'] / 2, cx + ppd['size_x_mm'] / 2),
                y_bounds=(cy - ppd['size_y_mm'] / 2, cy + ppd['size_y_mm'] / 2),
            ))

    def solid_angles(self, positions):
        """(N, n_ppd) solid angles [sr] at event positions."""
        out = np.zeros((len(positions), len(self.ppds)))
        for k, ppd in enumerate(self.ppds):
            out[:, k] = rectangle_solid_angle(
                positions, ppd['x_bounds'], ppd['y_bounds'], ppd['plane_z'])
        return out

    def transport(self, energies_ev, positions):
        """
        Propagate light for N events. Draw order (scintillation RNG):
        per event: Poisson emitted count, binomial escaped, multinomial
        over PPDs+lost, binomial absorbed per PPD, escaped photon energies
        (PPD-absorbed first, by PPD index, then the rest).

        Returns dict of arrays: n_emitted, n_escaped, n_absorbed (N, n_ppd),
        omega_sr (N, n_ppd), escaped_energy_ev, ppd_energy_ev (N, n_ppd).
        """
        rng = self.rng
        n = len(energies_ev)
        n_ppd = len(self.ppds)
        omegas = self.solid_angles(positions) if n else np.zeros((0, n_ppd))
        res = {
            'n_emitted': np.zeros(n, dtype=np.int64),
            'n_escaped': np.zeros(n, dtype=np.int64),
            'n_absorbed': np.zeros((n, n_ppd), dtype=np.int64),
            'omega_sr': omegas,
            'escaped_energy_ev': np.zeros(n),
            'ppd_energy_ev': np.zeros((n, n_ppd)),
        }
        absorb = np.array([p['absorption_efficiency'] for p in self.ppds])
        for i in range(n):
            mean = self.light_yield_per_kev * energies_ev[i] / 1000.0
            n_emit = int(rng.poisson(mean)) if mean > 0 else 0
            n_esc = int(rng.binomial(n_emit, self.extraction_efficiency)) if n_emit else 0
            hit_p = omegas[i] / (4 * np.pi)
            probs = np.append(hit_p, max(0.0, 1.0 - hit_p.sum()))
            hits = rng.multinomial(n_esc, probs / probs.sum())[:n_ppd] if n_esc else np.zeros(n_ppd, int)
            n_abs = rng.binomial(hits, absorb) if n_esc else np.zeros(n_ppd, int)
            photon_e = self.spectrum.sample(rng, n_esc)
            start = 0
            for k in range(n_ppd):
                res['ppd_energy_ev'][i, k] = photon_e[start:start + n_abs[k]].sum()
                start += n_abs[k]
            res['n_emitted'][i] = n_emit
            res['n_escaped'][i] = n_esc
            res['n_absorbed'][i] = n_abs
            res['escaped_energy_ev'][i] = photon_e.sum()
        return res

    def summary(self):
        return {
            'light_yield_per_kev': self.light_yield_per_kev,
            'extraction_efficiency': self.extraction_efficiency,
            'photon_spectrum': self.spectrum.spec,
            'mean_photon_energy_ev': self.spectrum.mean_energy_ev,
            'seed': self.seed,
            'ppds': [{k: v for k, v in p.items()} for p in self.ppds],
        }


class ScintillationTruthWriter(_TruthTableWriter):
    """One row per signal event: light production and PPD collection."""

    FILE_NAME = 'scintillation_truth.hdf5'
    GROUP_NAME = 'scintillation_truth'
    ONSET_CONVENTION = 'sampled onset sample before template pretrigger subtraction'

    def __init__(self, save_path, channel_names, fs, n_samples,
                 n_events_per_series, pretrigger_samples, ppd_sides,
                 config_json=None):
        self.DTYPES = {
            'global_event_idx': 'u8', 'onset_sample': 'i8',
            'energy_true_eV': 'f8', 'energy_gaas_phonon_eV': 'f8',
            'n_photons_emitted': 'i8', 'n_photons_escaped': 'i8',
            'escaped_energy_eV': 'f8',
            'position_x_mm': 'f8', 'position_y_mm': 'f8', 'position_z_mm': 'f8',
        }
        self.ppd_sides = list(ppd_sides)
        for side in self.ppd_sides:
            self.DTYPES[f'omega_{side}_sr'] = 'f8'
            self.DTYPES[f'n_photons_absorbed_{side}'] = 'i8'
            self.DTYPES[f'energy_ppd_{side}_eV'] = 'f8'
        extra = {'ppd_sides': json.dumps(self.ppd_sides)}
        if config_json is not None:
            extra['config_json'] = config_json
        super().__init__(save_path, channel_names, fs, n_samples,
                         n_events_per_series, pretrigger_samples, extra_attrs=extra)

    def append(self, global_event_idx, onsets, energies, positions, light):
        n = len(onsets)
        if n == 0:
            return 0
        rows = {
            'global_event_idx': np.full(n, global_event_idx, dtype=np.uint64),
            'onset_sample': np.asarray(onsets, dtype=np.int64),
            'energy_true_eV': np.asarray(energies, dtype=np.float64),
            'energy_gaas_phonon_eV': np.asarray(energies) - light['escaped_energy_ev'],
            'n_photons_emitted': light['n_emitted'],
            'n_photons_escaped': light['n_escaped'],
            'escaped_energy_eV': light['escaped_energy_ev'],
            'position_x_mm': positions[:, 0],
            'position_y_mm': positions[:, 1],
            'position_z_mm': positions[:, 2],
        }
        for k, side in enumerate(self.ppd_sides):
            rows[f'omega_{side}_sr'] = light['omega_sr'][:, k]
            rows[f'n_photons_absorbed_{side}'] = light['n_absorbed'][:, k]
            rows[f'energy_ppd_{side}_eV'] = light['ppd_energy_ev'][:, k]
        return self._write_rows(rows)
