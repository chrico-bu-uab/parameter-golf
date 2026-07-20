"""
Shared methods for the CMDT (Complexity-Mediated Dimensional Transition) tests.

Hypothesis under test: the effective dimensionality of the galaxy distribution
changes with cosmic epoch (higher at high redshift if CMDT is right).

This module fixes the methodological problems of the first-pass scripts:

1. EQUAL-N SUBSAMPLING. Fractal-dimension estimators are biased by sample
   size, and the redshift bins differ in N by up to ~400x. Every bin is now
   measured on resampled subsets of a COMMON size, with the spread across
   resamples giving an error bar. Comparing bins at different N is not valid.
2. FITTED SCALING RANGE. The dimension is the slope of log C(r) vs log r
   fitted by least squares over scales with enough pairs (>= min_pairs) and
   below saturation (C(r) <= max_C). The old "mean of np.gradient filtered
   to (0, 5)" both truncates noise asymmetrically and averages outside the
   scaling regime.
3. SEEDED RNG everywhere (numpy Generator passed explicitly) so runs are
   reproducible.
4. FAST correlation integral: one histogram + cumsum over pdist instead of a
   Python loop over scales. This makes 200-trial null tests cheap.
5. Comoving distances via a cached interpolation grid (astropy integrates
   per-call otherwise, which dominates the null-test runtime).
6. k-NN dimension uses the Levina-Bickel MLE instead of the ad-hoc
   two-neighbor ratio.
"""

import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors
from astropy.cosmology import Planck18


# =============================================================================
# COORDINATES
# =============================================================================

_DC_GRID_Z = np.linspace(1e-4, 16.0, 4000)
_DC_GRID_D = Planck18.comoving_distance(_DC_GRID_Z).value  # Mpc


def comoving_distance_fast(z):
    """Comoving distance (Mpc) via interpolation of Planck18 (z < 16)."""
    return np.interp(z, _DC_GRID_Z, _DC_GRID_D)


def radec_to_comoving(ra, dec, redshift):
    """Convert sky positions + redshift to comoving Cartesian coords (Mpc)."""
    d_c = comoving_distance_fast(np.asarray(redshift, dtype=float))
    ra_rad = np.radians(np.asarray(ra, dtype=float))
    dec_rad = np.radians(np.asarray(dec, dtype=float))

    x = d_c * np.cos(dec_rad) * np.cos(ra_rad)
    y = d_c * np.cos(dec_rad) * np.sin(ra_rad)
    z_coord = d_c * np.sin(dec_rad)

    return np.column_stack([x, y, z_coord])


def project_flat_sky(ra, dec):
    """Project RA/Dec (deg) to a flat 2D plane (deg). Fine for small fields."""
    return np.column_stack([np.asarray(ra) * np.cos(np.radians(np.asarray(dec))),
                            np.asarray(dec)])


# =============================================================================
# DATA LOADING
# =============================================================================

def load_ceers(path='ceers_cat_v1.0.fits'):
    """CEERS DR1.0 photometric catalog, filtered to valid photo-z.

    Returns a dict of arrays: ra, dec, z, z_sigma (half-width of the 68%
    photo-z interval, floored at 0.02(1+z) to avoid zero-width intervals).
    """
    import fitsio  # local import: estimator-only users don't need cfitsio
    cat = fitsio.read(path, columns=['RA', 'DEC', 'LP_Z_MED',
                                     'LP_Z_MED68_LOW', 'LP_Z_MED68_HIGH'])
    good = cat['LP_Z_MED'] > 0
    cat = cat[good]
    z = cat['LP_Z_MED'].astype(float)
    sigma = (cat['LP_Z_MED68_HIGH'] - cat['LP_Z_MED68_LOW']).astype(float) / 2.0
    sigma = np.maximum(sigma, 0.02 * (1 + z))
    return {'ra': cat['RA'].astype(float), 'dec': cat['DEC'].astype(float),
            'z': z, 'z_sigma': sigma}


def load_jades(path):
    """JADES NIRCam photometry catalog (DR2 GOODS-S deep / DR3 GOODS-N).

    Positions live in the FLAG extension, EAZY photo-z in the PHOTOZ
    extension; rows are ID-aligned. Keeps non-stars with a valid photo-z:
    FLAG_ST is uint16 with stars = 1 and 32768 for everything else (the
    readme's "galaxy = 0" is not what the files contain). Returns the same
    dict shape as load_ceers: ra, dec, z, z_sigma (half-width of the 68%
    interval, floored at 0.02(1+z)).
    """
    import fitsio  # local import: estimator-only users don't need cfitsio
    flag = fitsio.read(path, ext='FLAG', columns=['ID', 'RA', 'DEC',
                                                  'FLAG_ST'])
    photoz = fitsio.read(path, ext='PHOTOZ', columns=['ID', 'EAZY_z_a',
                                                      'EAZY_l68', 'EAZY_u68'])
    if not np.array_equal(flag['ID'], photoz['ID']):
        raise ValueError(f"{path}: FLAG and PHOTOZ extensions not ID-aligned")
    good = (photoz['EAZY_z_a'] > 0) & (flag['FLAG_ST'] != 1)
    z = photoz['EAZY_z_a'][good].astype(float)
    sigma = (photoz['EAZY_u68'] - photoz['EAZY_l68'])[good].astype(float) / 2.0
    sigma = np.maximum(sigma, 0.02 * (1 + z))
    return {'ra': flag['RA'][good].astype(float),
            'dec': flag['DEC'][good].astype(float),
            'z': z, 'z_sigma': sigma}


def load_cosmosweb(path='cosmosweb_tap_v1.fits'):
    """COSMOS2025 / COSMOS-Web DR1 extract (CDS VizieR J/A+A/704/A339).

    The file is the TAP join of the `phot` and `lephare` tables registered
    in data.py (see specs/cosmos-web-field.md). z is the median of the
    LePhare zPDF; keeps non-stars (LePhare type != 1) with a valid photo-z.
    Returns the same dict shape as load_ceers: ra, dec, z, z_sigma
    (half-width of the 68% interval, floored at 0.02(1+z)).
    """
    import fitsio  # local import: estimator-only users don't need cfitsio
    cat = fitsio.read(path)
    good = (cat['zPDF-med'] > 0) & (cat['Type'] != 1)
    cat = cat[good]
    z = cat['zPDF-med'].astype(float)
    sigma = (cat['zPDF-u68'] - cat['zPDF-l68']).astype(float) / 2.0
    sigma = np.maximum(sigma, 0.02 * (1 + z))
    return {'ra': cat['RAJ2000'].astype(float),
            'dec': cat['DEJ2000'].astype(float),
            'z': z, 'z_sigma': sigma}


def load_desi(path='zpix-sv3-bright.fits', z_max=2.0):
    """DESI SV3-bright zpix catalog: good redshift, GALAXY spectra only.

    The old loader kept ~3,600 QSOs; SPECTYPE == 'GALAXY' removes them.
    """
    import fitsio  # local import: estimator-only users don't need cfitsio
    cat = fitsio.read(path, columns=['TARGET_RA', 'TARGET_DEC', 'Z',
                                     'ZWARN', 'SPECTYPE'])
    good = ((cat['Z'] > 0.01) & (cat['Z'] < z_max) & (cat['ZWARN'] == 0)
            & (cat['SPECTYPE'] == 'GALAXY'))
    cat = cat[good]
    return {'ra': cat['TARGET_RA'].astype(float),
            'dec': cat['TARGET_DEC'].astype(float),
            'z': cat['Z'].astype(float)}


# =============================================================================
# DIMENSION ESTIMATORS
# =============================================================================

def correlation_integral(positions, scales):
    """C(r) and cumulative pair counts at each scale, in one histogram pass."""
    dists = pdist(positions)
    n = len(positions)
    n_pairs = n * (n - 1) / 2
    edges = np.concatenate([[0.0], scales])
    counts = np.cumsum(np.histogram(dists, bins=edges)[0])
    return counts / n_pairs, counts


def fit_correlation_dimension(positions, scales, min_pairs=20, max_C=0.5):
    """Correlation dimension as a least-squares slope over the scaling range.

    The fit uses only scales with >= min_pairs pairs (shot-noise floor) and
    C(r) <= max_C (saturation ceiling). Returns (dim, dim_stderr,
    dims_vs_scale, C_r); dim is NaN when fewer than 4 scales qualify.
    dims_vs_scale is the local log-log gradient, for diagnostic plots only.
    """
    C_r, counts = correlation_integral(positions, scales)
    C_safe = np.maximum(C_r, 1e-12)
    log_r = np.log10(scales)
    log_C = np.log10(C_safe)
    dims_vs_scale = np.gradient(log_C, log_r)

    valid = (counts >= min_pairs) & (C_r <= max_C)
    if valid.sum() < 4:
        return np.nan, np.nan, dims_vs_scale, C_r

    fit = stats.linregress(log_r[valid], log_C[valid])
    return fit.slope, fit.stderr, dims_vs_scale, C_r


def knn_dimension_mle(positions, k=20):
    """Levina-Bickel (2004) maximum-likelihood intrinsic dimension.

    m(x) = [ (1/(k-1)) * sum_{j<k} ln(r_k(x)/r_j(x)) ]^-1, aggregated over
    points by the median for robustness. Returns (median, robust std).
    """
    k = min(k, len(positions) - 1)
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(positions)
    distances, _ = nbrs.kneighbors(positions)
    r = distances[:, 1:]  # drop self-distance
    with np.errstate(divide='ignore', invalid='ignore'):
        log_ratios = np.log(r[:, -1:] / r[:, :-1])
        m_inv = log_ratios.mean(axis=1)
        m = 1.0 / m_inv
    m = m[np.isfinite(m) & (m > 0)]
    if len(m) == 0:
        return np.nan, np.nan
    mad = stats.median_abs_deviation(m, scale='normal')
    return float(np.median(m)), float(mad / np.sqrt(len(m)))


def box_counting_dimension(positions, box_sizes):
    """Box-counting dimension: local slopes of log N(r) vs log(1/r)."""
    pos_min = positions.min(axis=0)
    pos_range = positions.max(axis=0) - pos_min
    pos_range[pos_range == 0] = 1
    pos_norm = (positions - pos_min) / pos_range

    counts = []
    for box_size in box_sizes:
        idx = np.floor(pos_norm / box_size).astype(np.int64)
        counts.append(len(np.unique(idx, axis=0)))
    counts = np.array(counts)

    dims = -np.gradient(np.log10(counts), np.log10(box_sizes))
    return dims, counts


# =============================================================================
# EQUAL-N MEASUREMENT (the core fix)
# =============================================================================

def subsample(arrs, n, rng):
    """Draw the same random subset of n rows from each array in arrs."""
    total = len(arrs[0])
    if total <= n:
        return arrs
    idx = rng.choice(total, n, replace=False)
    return [a[idx] for a in arrs]


def equal_n_dimension(positions, scales, n_sub, rng, n_resample=10,
                      min_pairs=20, max_C=0.5):
    """Correlation dimension at a fixed sample size.

    Draws n_resample subsets of n_sub points and fits each; returns
    (mean, err, mean dims_vs_scale, mean C_r). The err is the std across
    resamples (subsampling + fit noise at the COMMON N); when the bin is not
    larger than n_sub there is only one draw, and the fit's own standard
    error is reported instead of a spurious 0.
    """
    dims, errs, curves, C_rs = [], [], [], []
    n_draws = n_resample if len(positions) > n_sub else 1
    for _ in range(n_draws):
        (pos,) = subsample([positions], n_sub, rng)
        pos = pos - pos.mean(axis=0)
        d, stderr, dvs, C_r = fit_correlation_dimension(pos, scales,
                                                        min_pairs, max_C)
        if np.isfinite(d):
            dims.append(d)
            errs.append(stderr)
            curves.append(dvs)
            C_rs.append(C_r)
    if not dims:
        return np.nan, np.nan, np.full(len(scales), np.nan), np.full(len(scales), np.nan)
    err = np.std(dims) if len(dims) > 1 else errs[0]
    return (float(np.mean(dims)), float(err),
            np.mean(curves, axis=0), np.mean(C_rs, axis=0))


# =============================================================================
# TREND + NULL-TEST STATISTICS
# =============================================================================

def trend_statistics(z_mids, dims):
    """Pearson r and Spearman rho of dimension vs redshift."""
    z_mids = np.asarray(z_mids, dtype=float)
    dims = np.asarray(dims, dtype=float)
    ok = np.isfinite(dims)
    if ok.sum() < 3:
        return {'pearson_r': np.nan, 'spearman_rho': np.nan}
    return {'pearson_r': float(stats.pearsonr(z_mids[ok], dims[ok])[0]),
            'spearman_rho': float(stats.spearmanr(z_mids[ok], dims[ok])[0])}


def two_sided_p(null_values, real_value):
    """Two-sided empirical p-value: doubled rank in the null, +1-corrected.

    p = 2 * min(#{null <= real} + 1, #{null >= real} + 1) / (n + 1), capped
    at 1. Extremeness is relative to the null's own distribution, so nulls
    centered away from 0 are handled correctly; the old |null| >= |real|
    count implicitly assumed a zero-centered null and reported p ~ 1 for a
    real value far BELOW an all-positive null (first bit by the TNG
    matched-tracer calibration, null rho ~ +0.58 vs observed -0.20). For
    symmetric zero-centered nulls the two definitions agree to ~1/n. The
    +1 keeps p > 0 with finite trials (Phipson & Smyth 2010).
    """
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[np.isfinite(null_values)]
    if len(null_values) == 0 or not np.isfinite(real_value):
        return np.nan
    n_le = np.sum(null_values <= real_value)
    n_ge = np.sum(null_values >= real_value)
    p = 2.0 * (min(n_le, n_ge) + 1) / (len(null_values) + 1)
    return float(min(1.0, p))


def null_summary(null_values, real_value):
    """Mean, std, sigma-distance and two-sided p of a null distribution."""
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[np.isfinite(null_values)]
    mean = float(np.mean(null_values))
    std = float(np.std(null_values))
    sigma = (real_value - mean) / std if std > 0 else np.nan
    return {'mean': mean, 'std': std, 'sigma': float(sigma),
            'p': two_sided_p(null_values, real_value),
            'n_trials': int(len(null_values))}


# =============================================================================
# BACKWARD-COMPATIBLE ENTRY POINTS (pipeline.py / test_highz.py)
# =============================================================================

def test_cmdt_hypothesis(galaxy_data, z_col='z', ra_col='ra', dec_col='dec',
                         seed=42):
    """Per-redshift-bin correlation dimension at a common sample size."""
    rng = np.random.default_rng(seed)
    redshift_bins = [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 6.0), (6.0, 15.0)]
    scales = np.logspace(0, 2.5, 25)

    bin_sizes = []
    for z_min, z_max in redshift_bins:
        mask = (galaxy_data[z_col] > z_min) & (galaxy_data[z_col] < z_max)
        bin_sizes.append(int(mask.sum()))
    usable = [n for n in bin_sizes if n >= 100]
    if not usable:
        return []
    n_common = min(min(usable), 2000)

    results = []
    for (z_min, z_max), n_bin in zip(redshift_bins, bin_sizes):
        if n_bin < 100:
            print(f"Skipping z=[{z_min}, {z_max}]: only {n_bin} galaxies")
            continue
        mask = (galaxy_data[z_col] > z_min) & (galaxy_data[z_col] < z_max)
        subset = galaxy_data[mask]
        positions = radec_to_comoving(subset[ra_col], subset[dec_col],
                                      subset[z_col])
        dim, dim_err, dvs, _ = equal_n_dimension(positions, scales, n_common, rng)
        results.append({'z_range': (z_min, z_max), 'n_galaxies': n_bin,
                        'n_used': n_common, 'mean_dim': dim, 'dim_err': dim_err,
                        'dim_vs_scale': dvs, 'scales': scales})
        print(f"z=[{z_min}, {z_max}]: {n_bin} galaxies "
              f"(measured at n={n_common}), dim = {dim:.2f} +/- {dim_err:.2f}")
    return results


def plot_cmdt_results(results):
    """Dimension vs redshift and scale-dependence, with error bars."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    z_vals = [np.mean(r['z_range']) for r in results]
    dim_vals = [r['mean_dim'] for r in results]
    dim_errs = [r['dim_err'] for r in results]
    ax[0].errorbar(z_vals, dim_vals, yerr=dim_errs, fmt='o-', markersize=7,
                   color='#0072B2', capsize=3)
    ax[0].axhline(3, ls='--', color='gray', alpha=0.6, label='3D reference')
    ax[0].set_xlabel('Redshift')
    ax[0].set_ylabel('Correlation dimension (equal-N)')
    ax[0].set_title('CMDT test: dimension vs cosmic epoch')
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    cmap = plt.cm.viridis
    for i, r in enumerate(results):
        ax[1].plot(r['scales'], r['dim_vs_scale'],
                   color=cmap(i / max(len(results) - 1, 1)),
                   label=f"z={r['z_range']}")
    ax[1].axhline(3, ls='--', color='gray', alpha=0.5)
    ax[1].set_xscale('log')
    ax[1].set_xlabel('Scale (Mpc)')
    ax[1].set_ylabel('Local dimension')
    ax[1].set_title('Scale-dependent dimensionality')
    ax[1].legend(fontsize=8)
    ax[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig
