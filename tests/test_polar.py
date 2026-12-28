"""The continuation of a patch across the pole (pvtend.polar)."""
from __future__ import annotations

import numpy as np
import pytest

from pvtend.polar import (
    far_side_rows,
    geographic_latitude,
    negates_across_pole,
    plan_continuation,
)


class TestSignRule:
    """The far-side frame is (east, south): odd counts of y factors change sign."""

    @pytest.mark.parametrize("key", [
        "v", "v_anom_3d", "v_rot_anom", "v_har_anom", "v_rot_anom_residual_ppvi",
        "pv_anom_dy_3d", "pv_total_dy", "pv_dx_dy", "pv_total_dx_dy_3d", "pv_anom_dx_dy",
        "u_dy", "v_dx",
    ])
    def test_odd_number_of_y_factors_negates(self, key):
        assert negates_across_pole(key)

    @pytest.mark.parametrize("key", [
        "theta", "theta_dot", "pv_bar_dp", "pv_anom_dt", "pv_dx_dx_3d", "pv_dy_dy", "pv_anom_dx_dx", "pv_anom_dy_dy_3d",
        "u", "u_3d", "u_bar", "u_rot", "u_div_adiabatic", "u_rot_anom_ppvi_upper_p_3d",
        "u_rot_anom_sph_3d", "pv_bar_dx", "pv_total_dx", "pv_dx_3d",
        "u_anom_pv_bar_dx_3d", "v_bar_pv_anom_dy", "u_div_adiabatic_pv_anom_dx",
        "pv", "pv_anom_3d", "z", "t", "q", "w", "w_anom", "w_adiabatic_3d", "Q",
        "w_anom_pv_bar_dp", "pv_split_mask_3d", "phi_3d", "z_m_3d", "v_dy",
    ])
    def test_even_number_of_y_factors_does_not(self, key):
        assert not negates_across_pole(key)


class TestPlan:
    ERA5 = np.arange(90.0, -0.1, -1.5)                       # north first, 61 rows
    F09 = -90.0 + np.arange(192) * (180.0 / 191.0)          # south first, pole last

    def test_no_rows_past_the_pole_means_no_plan(self):
        assert plan_continuation(self.ERA5, 240, 20, 20, 20, 1.5) is None

    def test_era5_rows_are_mirrored_onto_the_antimeridian(self):
        # Centre at 82.5 N: 5 rows to the pole, 15 rows past it.
        plan = plan_continuation(self.ERA5, 240, 20, 5, 20, 1.5)
        assert plan is not None
        assert plan.col_shift == 120
        np.testing.assert_array_equal(plan.slots, np.arange(26, 41))
        np.testing.assert_allclose(plan.nominal_lat, 90.0 + 1.5 * np.arange(1, 16))
        np.testing.assert_allclose(self.ERA5[plan.src_rows], 90.0 - 1.5 * np.arange(1, 16))
        np.testing.assert_array_equal(plan.far_columns(np.array([0, 5, 239]), 240),
                                      [120, 125, 119])

    def test_f09_rows_are_mirrored_too(self):
        dlat = 180.0 / 191.0
        ilat = 185                                            # 84.35 N
        eff_north = 191 - ilat
        plan = plan_continuation(self.F09, 288, 32, eff_north, 32, dlat)
        assert plan is not None and plan.col_shift == 144
        assert plan.slots.size == 32 - eff_north
        np.testing.assert_allclose(self.F09[plan.src_rows],
                                   90.0 - dlat * np.arange(1, plan.slots.size + 1))

    def test_a_grid_without_a_pole_row_is_not_continued(self):
        lat = np.arange(0.5, 90.0, 1.0)                       # 0.5 .. 89.5
        assert plan_continuation(lat, 360, 30, 5, 30, 1.0) is None

    def test_odd_longitude_count_is_not_continued(self):
        assert plan_continuation(self.ERA5, 241, 20, 5, 20, 1.5) is None


def test_geographic_latitude_and_far_rows():
    lat_vec = np.array([np.nan, 60.0, 88.5, 90.0, 91.5, 100.5])
    np.testing.assert_allclose(geographic_latitude(lat_vec)[1:], [60.0, 88.5, 90.0, 88.5, 79.5])
    np.testing.assert_array_equal(far_side_rows(lat_vec), [False, False, False, False, True, True])


def test_far_side_fields_match_finite_differences_on_the_patch():
    """Analytic fields on the sphere, patch at 75 N cut by the extractor.

    On the rows past the pole, the stored x, y and mixed derivatives and the
    stored winds of a gradient field must equal finite differences of the
    stored scalars taken on the patch grid itself.
    """
    import pandas as pd
    import xarray as xr

    import pvtend.tendency as T

    a = 6.371e6
    lat = np.arange(90.0, -90.01, -1.5)
    lon = np.arange(0.0, 360.0, 1.5)
    P, L = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    fields = {
        # smooth on the sphere: x^2 - y^2 + y + z and a second scalar chi
        "f": np.cos(P)**2 * np.cos(2*L) + np.cos(P) * np.sin(L) + np.sin(P),
        "f_dx": (-2*np.cos(P)*np.sin(2*L) + np.cos(L)) / a,
        "f_dy": (-2*np.cos(P)*np.sin(P)*np.cos(2*L) - np.sin(P)*np.sin(L) + np.cos(P)) / a,
        "f_dx_dy": 2*np.sin(P)*np.sin(2*L) / a**2,
        "chi": np.cos(P)*np.cos(L) + np.sin(P)**2 + np.cos(P)*np.sin(P)*np.sin(L),
        "u": (-np.sin(L) + np.sin(P)*np.cos(L)) / a,
        "v": (-np.sin(P)*np.cos(L) + 2*np.sin(P)*np.cos(P) + np.cos(2*P)*np.sin(L)) / a,
    }
    ts = pd.Timestamp("2000-01-01")
    dims = ("valid_time", "pressure_level", "latitude", "longitude")
    ds = xr.Dataset({k: (dims, x[None, None]) for k, x in fields.items()},
                    coords=dict(valid_time=[ts], pressure_level=[250],
                                latitude=lat, longitude=lon))
    grid = T._GridInfo(lat, lon, 30.0, 60.0)
    grid.lat_desc = True
    ilat = int(np.argmin(abs(lat - 75.0)))
    en, es = min(grid.LAT_PAD, ilat), min(grid.LAT_PAD, lat.size - 1 - ilat)
    lat_vec = T._patch_lat1d_full(ds, ilat, grid, en, es)
    cube = T._extract_cube_with_pads3d(ds, list(fields), ts, ilat, 20, [250], grid, en, es)
    c = {k: x[0] for k, x in cube.items()}

    d = np.deg2rad(1.5)
    cos = np.cos(np.deg2rad(geographic_latitude(lat_vec)))[:, None]

    def fdx(x):
        return (np.roll(x, -1, 1) - np.roll(x, 1, 1)) / (2 * a * cos * d)

    def fdy(x):  # patch rows ascend in nominal latitude
        return (np.roll(x, -1, 0) - np.roll(x, 1, 0)) / (2 * a * d)

    rows = np.where(far_side_rows(lat_vec))[0][1:-1]
    assert rows.size >= 5
    sl = (rows[:, None], np.arange(1, c["f"].shape[1] - 1)[None, :])
    pairs = {"f_dx": (c["f_dx"], fdx(c["f"])), "f_dy": (c["f_dy"], fdy(c["f"])),
             "f_dx_dy": (c["f_dx_dy"], fdy(fdx(c["f"]))),
             "u": (c["u"], fdx(c["chi"])), "v": (c["v"], fdy(c["chi"]))}
    for key, (stored, fd) in pairs.items():
        s, f = stored[sl].ravel(), fd[sl].ravel()
        assert np.corrcoef(s, f)[0, 1] > 0.9999, key
        assert np.max(abs(s - f)) < 2e-3 * np.max(abs(f)), key
