"""
nekabl -- exploratory analysis of atmospheric boundary layer LES from Neko and
Nek5000 (z is always the vertical direction).

Modules (each can be used on its own; the most used functions are also
available directly as nk.<function>):

    entrainment    inversion, entrainment fluxes / rates of momentum, heat, scalars
    case           read the Neko .case file (physical parameters)
    logfile        parse the run log (dt, CFL, iterations, timings)
    stats          read statistics (CSV, 3D stats fld, Nek5000 avg files)
    fields         read field files (fld) on box meshes, planes, averages
    sem            GLL helpers (exact derivatives, integrals, interpolation)
    profiles       raw statistics -> mean profiles (+ profile plots)
    diagnostics    u*, L, zi, w*, MOST / wall-model / SGS / resolution checks
    turbulence     budgets, eddy viscosity, spectra, autocorrelation, quadrants
    visualization  horizontal and vertical slices
    most           Monin-Obukhov functions (same as the Neko wall model)
    plotstyle      common figure setup (font size, DPI, LaTeX, colours)
    summary        one-page text summary of a run
    run            Run: one object per simulation folder (Neko or Nek5000)
    nek5000        Nek5000 interface (y-up rotation, KTH statistics, .par)
    explore        comprehensive exploration from the command line (nekabl-explore)
"""

from . import (case, diagnostics, entrainment, fields, logfile, most, nek5000, plotstyle, profiles,  # noqa: F401
               run, sem, stats, turbulence, visualization)
from .case import case_from_dict, read_case
from .diagnostics import (abl_height, abl_heights, cfl_dt, ekman_transport, plot_ekman,
                          plot_sgs, plot_similarity, plot_step_series,
                          plot_surface, surface_check,
                          plot_timeseries, plot_timestep, resolution, scales, sgs_fraction,
                          similarity, similarity_evolution, timeseries, wall_model_check)
from .entrainment import (entrainment_budget, entrainment_rates, entrainment_table, interface_composite,
                          inversion_height_map, inversion_layer, inversion_stats, plot_entrainment,
                          plot_entrainment_budget, plot_interface_composite, plot_inversion,
                          plot_inversion_map, quadrants_at_inversion, resolve_scalars)
from .fields import at_height, fluct, hmean, list_fields, read_field, read_fields, to_uniform
from .logfile import read_log
from .plotstyle import save, set_style, subplots
from .profiles import (derive, from_fields, geostrophic_wind, plot_fluxes, plot_hodograph,
                       plot_overview, plot_profiles,
                       plot_time_height, time_average)
from .stats import (load_stats, load_stats_fld, read_fluid_sgs_stats, read_fluid_stats,
                    read_nek5000_avg, read_scalar_sgs_stats, read_scalar_stats, read_stats_fld)

from .turbulence import (autocorrelation, eddy_viscosity, heat_flux_budget, integral_length,
                         pdf, plot_autocorrelation, plot_budget, plot_eddy_viscosity,
                         plot_joint_pdf, plot_pdf, plot_spectra, quadrant_analysis, spectrum,
                         theta_variance_budget, tke_budget)
from .visualization import hslice, plot_hslice, plot_hslices, plot_vslice, vslice
from .run import Run
from .turbulence import dissipation_from_fields

__version__ = "0.5.0"


def summarize(case_dir, output="output", log=None, last=None, print_it=True):
    """Text summary of a run (see nekabl.summary). Imported lazily so that
    `python -m nekabl.summary` works without warnings."""
    from .summary import summarize as _summarize
    return _summarize(case_dir, output, log, last, print_it)


def explore(runs, **kw):
    """Comprehensive exploration (all figures + summary) of one or more runs;
    see nekabl.explore / the `nekabl-explore` command."""
    from .explore import explore as _explore
    return _explore(runs, **kw)
