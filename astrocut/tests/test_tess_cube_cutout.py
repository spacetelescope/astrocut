import gc
import io
import shutil
import warnings
import weakref
import zipfile
from pathlib import Path
from typing import List

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning, NoWcsKeywordsFoundError

from ..cube_cutout import CubeCutout
from ..cube_factory import CubeFactory
from ..exceptions import DataWarning, InvalidInputError, InvalidQueryError
from ..tess_cube_cutout import TessCubeCutout
from .utils_for_test import create_test_ffis


@pytest.fixture
def img_size():
    """Fixture to return the image size"""
    return 10


@pytest.fixture
def num_images():
    """Fixture to return the number of images"""
    return 10


@pytest.fixture
def cutout_size():
    """Fixture to return the cutout size"""
    return 6


@pytest.fixture
def coordinates(cube_wcs, img_size):
    """Fixture to return the coordinates at the center of the images"""
    return cube_wcs.pixel_to_world(img_size // 2, img_size // 2)


@pytest.fixture
def cutout_lims(img_size, cutout_size):
    """Fixture to return the expected cutout limits"""
    return np.array(
        [
            [img_size // 2 - cutout_size // 2, img_size // 2 + cutout_size // 2],
            [img_size // 2 - cutout_size // 2, img_size // 2 + cutout_size // 2],
        ]
    )


@pytest.fixture
def ffi_files(tmpdir, img_size, num_images):
    """Fixture for creating test ffi files"""
    return create_test_ffis(img_size, num_images, dir_name=tmpdir)


@pytest.fixture
def cube_file(ffi_files: List[str], tmpdir):
    """Fixture for creating a cube file"""
    # Making the test cube
    cube_maker = CubeFactory()
    cube_file = cube_maker.make_cube(ffi_files, Path(tmpdir, "test_cube.fits"), verbose=False)

    return cube_file


@pytest.fixture
def cube_wcs(ffi_files: List[str], tmpdir):
    """Fixture to return the WCS of the cube"""
    # Read one of the input images to get the WCS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(fits.getheader(ffi_files[0], 1))


def test_tess_cube_cutout(cube_file, num_images, cutout_size, coordinates, cutout_lims):
    # Make Cutout
    cutouts = TessCubeCutout(cube_file, coordinates, cutout_size).cutouts
    cutout = cutouts[0]

    # Should return a list of CubeCutoutInstance objects
    assert isinstance(cutouts, list)
    assert isinstance(cutout, CubeCutout.CubeCutoutInstance)

    # Check cutout attributes
    assert cutout.shape == (num_images, cutout_size, cutout_size)
    assert np.all(cutout.cutout_lims == cutout_lims)
    assert np.all(cutout.aperture == 1)  # Cutout is entirely within the image

    # Compare data with input cube file
    with fits.open(cube_file) as hdul:
        data = np.transpose(hdul[1].data, (3, 2, 0, 1))
        assert np.all(
            data[0, :, cutout_lims[0, 0] : cutout_lims[0, 1], cutout_lims[1, 0] : cutout_lims[1, 1]] == cutout.data
        )
        assert np.all(
            data[1, :, cutout_lims[0, 0] : cutout_lims[0, 1], cutout_lims[1, 0] : cutout_lims[1, 1]]
            == cutout.uncertainty
        )

    # Check the cutout WCS
    cutout_wcs = cutout.wcs
    assert isinstance(cutout_wcs, WCS)
    assert np.all(np.round(cutout_wcs.world_to_pixel(coordinates)) == (cutout_size // 2, cutout_size // 2))
    assert cutout_wcs.pixel_shape == (cutout_size, cutout_size)
    # Goodness of fit measures compare the linear cutout WCS with the full FFI WCS
    yy, xx = np.mgrid[0:cutout_size, 0:cutout_size]
    xmin, ymin = cutout.cutout_lims[:, 0]
    seps = cutout_wcs.pixel_to_world(xx, yy).separation(cutout.cube_wcs.pixel_to_world(xx + xmin, yy + ymin)).deg
    assert np.isclose(cutout.wcs_fit["WCS_MSEP"][0], seps.max(), rtol=1e-3, atol=1e-10)
    assert cutout.wcs_fit["WCS_MSEP"][0] > 0
    assert np.isclose(cutout.wcs_fit["WCS_SIG"][0], np.sqrt((seps**2).sum()), rtol=1e-3, atol=1e-10)


def test_tess_cube_cutout_tpf(cube_file, num_images, cutout_size, coordinates, cutout_lims):
    # Make Cutout
    tpfs = TessCubeCutout(cube_file, coordinates, cutout_size).tpf_cutouts
    tpf = tpfs[0]

    # Should return a list of HDUList objects
    assert isinstance(tpfs, list)
    assert isinstance(tpf, fits.HDUList)

    # Check primary header values
    primary_header = tpf[0].header
    assert primary_header["RA_OBJ"] == coordinates.ra.deg
    assert primary_header["DEC_OBJ"] == coordinates.dec.deg
    assert primary_header["FFI_TYPE"] == "SPOC"
    assert primary_header["CREATOR"] == "astrocut"
    assert primary_header["ORIGIN"] == "STScI/MAST"
    assert primary_header["TELAPSE"] == primary_header["TSTOP"] - primary_header["TSTART"]

    # Get units from BinTableHDU
    cols = tpf[1].columns.info("name, unit", output=False)
    cols_dict = dict(zip(*cols.values()))

    # Primary header values
    assert primary_header["TIMEREF"] == "SOLARSYSTEM"
    assert primary_header["TASSIGN"] == "SPACECRAFT"
    assert cols_dict["FLUX"] == "e-/s"
    assert tpf[1].data.field("CADENCENO").all() == 0.0

    # Check for header keyword propagation in EXT 1 and 2
    ext1_header = tpf[1].header
    ext2_header = tpf[2].header
    assert ext1_header["FFI_TYPE"] == ext2_header["FFI_TYPE"] == primary_header["FFI_TYPE"]
    assert ext1_header["CREATOR"] == ext2_header["CREATOR"] == primary_header["CREATOR"]
    assert ext1_header["BJDREFI"] == ext2_header["BJDREFI"] == primary_header["BJDREFI"]

    # Check timeseries data
    table = tpf[1].data
    assert tpf[1].data.shape[0] == num_images
    assert np.all(table["TIME"] == (np.arange(num_images) + 0.5))

    # Check data table columns
    assert len(table.columns) == 12
    assert "TIME" in table.columns.names
    assert "FLUX" in table.columns.names
    assert "FLUX_ERR" in table.columns.names
    assert "FFI_FILE" in table.columns.names

    # Check flux data
    flux = table["FLUX"]
    assert flux.shape == (num_images, cutout_size, cutout_size)
    assert flux.dtype.type == np.float32

    # Check flux error data
    err = table["FLUX_ERR"]
    assert err.shape == (num_images, cutout_size, cutout_size)
    assert err.dtype.type == np.float32

    # Compare data with input cube file
    with fits.open(cube_file) as hdul:
        data = np.transpose(hdul[1].data, (3, 2, 0, 1))
        assert np.all(data[0, :, cutout_lims[0, 0] : cutout_lims[0, 1], cutout_lims[1, 0] : cutout_lims[1, 1]] == flux)
        assert np.all(data[1, :, cutout_lims[0, 0] : cutout_lims[0, 1], cutout_lims[1, 0] : cutout_lims[1, 1]] == err)

    # Check aperture HDU
    aper = tpf[2].data
    assert np.all(aper == 1)
    assert aper.shape == (cutout_size, cutout_size)
    assert aper.dtype.type == np.int32

    # Check for WCS keywords in PIXELS extension header
    expected_kwds = {
        "WCAX4": 2,
        "1CTYP4": "RA---TAN",
        "1CRPX4": 3.4998997596363,
        "1CRVL4": 256.88385561361,
        "1CUNI4": "deg",
    }
    for kwd, val in expected_kwds.items():
        assert kwd in ext1_header
        if isinstance(val, float):
            assert np.isclose(ext1_header[kwd], val)
        else:
            assert ext1_header[kwd] == val

    tpf.close()


def test_tess_cutout_partial(cube_file, cutout_size, cube_wcs, img_size, coordinates, num_images):
    # Off the top
    coord = cube_wcs.pixel_to_world(0, img_size // 2)
    cutout = TessCubeCutout(cube_file, coord, cutout_size).cutouts[0]
    offset = cutout_size // 2
    assert np.all(np.isnan(cutout.data[:, :, :offset]))
    assert np.all(cutout.aperture[:, :offset] == 0)
    assert np.all(np.isnan(cutout.uncertainty[:, :, :offset]))

    # Off the bottom
    coord = cube_wcs.pixel_to_world(img_size, img_size // 2)
    cutout = TessCubeCutout(cube_file, coord, cutout_size).cutouts[0]
    assert np.all(np.isnan(cutout.data[:, :, offset:]))
    assert np.all(cutout.aperture[:, offset:] == 0)
    assert np.all(np.isnan(cutout.uncertainty[:, :, offset:]))

    # Off the left, integer fill value
    coord = cube_wcs.pixel_to_world(img_size // 2, 0)
    cutout = TessCubeCutout(cube_file, coord, cutout_size, fill_value=0).cutouts[0]
    assert np.all(cutout.data[:, :offset, :] == 0)
    assert np.all(cutout.aperture[:offset, :] == 0)
    assert np.all(cutout.uncertainty[:, :offset, :] == 0)

    # Off the right, float fill value
    coord = cube_wcs.pixel_to_world(img_size // 2, img_size)
    cutout = TessCubeCutout(cube_file, coord, cutout_size, fill_value=1.5).cutouts[0]
    assert np.all(cutout.data[:, offset:, :] == 1.5)
    assert np.all(cutout.aperture[offset:, :] == 0)
    assert np.all(cutout.uncertainty[:, offset:, :] == 1.5)

    # Large cutout that goes off all sides. Use center coordinate
    cutout_size = [120, 140]
    diff_width = (cutout_size[0] - img_size) // 2
    diff_height = (cutout_size[1] - img_size) // 2
    cutout = TessCubeCutout(cube_file, coordinates, cutout_size).cutouts[0]
    cutout_mask = np.zeros((num_images, cutout_size[1], cutout_size[0]), dtype=bool)
    cutout_mask[:, diff_height : diff_height + img_size, diff_width : diff_width + img_size] = True
    aper_mask = np.zeros((cutout_size[1], cutout_size[0]), dtype=bool)
    aper_mask[diff_height : diff_height + img_size, diff_width : diff_width + img_size] = True
    assert np.all(np.isnan(cutout.data[~cutout_mask]))
    assert np.all(cutout.aperture[~aper_mask] == 0)
    assert np.all(np.isnan(cutout.uncertainty[~cutout_mask]))


def test_tess_cube_cutout_batching(cube_file, tmpdir, cutout_size, coordinates, num_images):
    # Make copies of cube file
    copy1 = Path(tmpdir, "test_cube_1.fits")
    copy2 = Path(tmpdir, "test_cube_2.fits")
    shutil.copy(cube_file, copy1)
    shutil.copy(cube_file, copy2)
    input_files = [cube_file, copy1, copy2]

    # Make multiple cutouts at once
    cutout_size = (5, 3)
    cutouts = TessCubeCutout(input_files, coordinates, cutout_size).cutouts

    # Should return a list of CubeCutoutInstance objects
    assert isinstance(cutouts, list)
    assert len(cutouts) == 3
    assert isinstance(cutouts[0], CubeCutout.CubeCutoutInstance)

    # Check shape of data in cutout
    expected_shape = (num_images, cutout_size[1], cutout_size[0])
    assert cutouts[0].shape == cutouts[1].shape == cutouts[2].shape == expected_shape
    assert np.all(cutouts[0].data == cutouts[1].data)
    assert np.all(cutouts[0].data == cutouts[2].data)
    assert (
        cutouts[0].uncertainty.shape == cutouts[1].uncertainty.shape == cutouts[2].uncertainty.shape == expected_shape
    )
    assert np.all(cutouts[0].uncertainty == cutouts[1].uncertainty)
    assert np.all(cutouts[0].uncertainty == cutouts[2].uncertainty)
    assert (
        cutouts[0].aperture.shape
        == cutouts[1].aperture.shape
        == cutouts[2].aperture.shape
        == (cutout_size[1], cutout_size[0])
    )
    assert np.all(cutouts[0].aperture == cutouts[1].aperture)
    assert np.all(cutouts[0].aperture == cutouts[2].aperture)


def test_tess_cube_cutout_write_to_tpf(cube_file, tmpdir, cutout_size, coordinates):
    # Make cutout
    cutout = TessCubeCutout(cube_file, coordinates, cutout_size)

    # Write to TPF with output_file specified
    cutout_paths = cutout.write_as_tpf(tmpdir, "cutout.fits")
    cutout_path = cutout_paths[0]

    # Should return a list of filepaths
    assert isinstance(cutout_paths, list)
    assert isinstance(cutout_path, str)

    # Check pathname
    assert Path(cutout_path).exists()
    assert "cutout.fits" in cutout_path
    assert str(tmpdir) in cutout_path

    # Check that file can be opened with fits
    with fits.open(cutout_path) as hdul:
        assert isinstance(hdul, fits.HDUList)

    # Write to TPF without output_file specified
    cutout_path = cutout.write_as_tpf(tmpdir)[0]

    # Check pathname
    assert Path(cutout_path).exists()
    assert str(tmpdir) in cutout_path
    assert "test" in cutout_path
    assert f"{coordinates.ra.value:.7f}" in cutout_path
    assert f"{coordinates.dec.value:.7f}" in cutout_path
    assert f"{cutout_size}-x-{cutout_size}" in cutout_path
    assert "astrocut" in cutout_path


def test_tess_cube_cutout_write_to_tpf_legacy_filenames(cube_file, tmpdir, cutout_size, coordinates):
    # Make cutout, then write with legacy_filenames enabled
    cutout = TessCubeCutout(cube_file, coordinates, cutout_size)

    # Write to TPF without output_file specified
    cutout_path = cutout.write_as_tpf(tmpdir, legacy_filenames=True)[0]

    # Check pathname uses the legacy format: 6-decimal RA/Dec and "x" separator (no hyphens)
    assert Path(cutout_path).exists()
    assert f"{coordinates.ra.value:.6f}" in cutout_path
    assert f"{coordinates.dec.value:.6f}" in cutout_path
    assert f"{cutout_size}x{cutout_size}" in cutout_path
    assert "-x-" not in cutout_path
    assert "astrocut" in cutout_path


def test_tess_cube_cutout_write_to_zip(cube_file, cutout_size, coordinates, tmpdir):
    # Single cube input; expect one TPF member in zip
    cutout = TessCubeCutout(cube_file, coordinates, cutout_size)
    zip_path = cutout.write_as_zip(output_dir=tmpdir)
    assert Path(zip_path).exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert len(names) == 1
        name = names[0]
        assert name.endswith("_astrocut.fits")
        # Open the TPF from the zip
        data = zf.read(name)
        with fits.open(io.BytesIO(data)) as hdul:
            assert isinstance(hdul, fits.HDUList)
            # Primary + PIXELS + APERTURE
            assert len(hdul) == 3
            assert hdul[1].header.get("EXTNAME") == "PIXELS"
            assert hdul[2].header.get("EXTNAME") == "APERTURE"


def test_tess_cube_cutout_s3():
    # Test case: Proxima Cen in Sector 38 (Camera 2, CCD 2)
    # Make a cutout from cloud cube file
    coord = SkyCoord(217.42893801, -62.67949189, unit="deg", frame="icrs")
    cube_file = "s3://stpubdata/tess/public/mast/tess-s0038-2-2-cube.fits"
    tpf = TessCubeCutout(cube_file, coord, 3).tpf_cutouts[0]

    # Check the cutout for proper shape and some values
    assert tpf[1].data.shape == (3705,)
    table = tpf[1].data
    assert np.isclose(table["TIME"][0], 2333.8614060219998)
    assert np.isclose(table["FLUX"][100][0, 0], 2329.8127)
    assert np.isclose(table["FLUX_ERR"][200][1, 2], 1.1239403)
    assert tpf[0].header["CAMERA"] == 2
    tpf.close()


def test_tess_cube_cutout_threads():
    # Using a cloud file to test multithreading
    cutout_size = 5
    coord = SkyCoord(217.42893801, -62.67949189, unit="deg", frame="icrs")
    cube_file = "s3://stpubdata/tess/public/mast/tess-s0038-2-2-cube.fits"

    # 1 thread condition (no threading) used as verification for the different thread conditions
    cutout_no_threads = TessCubeCutout(cube_file, coord, cutout_size, threads=1).tpf_cutouts[0]
    data_no_threads = cutout_no_threads[1].data

    # when threads="auto", number of threads is system dependent: cpu_count + 4, limited to max of 32
    # https://docs.python.org/3/library/concurrent.futures.html#threadpoolexecutor
    for threads in (4, "auto"):
        cutout_threads = TessCubeCutout(cube_file, coord, cutout_size, threads=threads).tpf_cutouts[0]
        data_threads = cutout_threads[1].data

        for ext_name in ("FLUX", "FLUX_ERR"):
            assert np.array_equal(data_no_threads[ext_name], data_threads[ext_name])


def test_tess_cube_cutout_not_in_footprint(cube_file):
    # Make a cutout with a coordinate outside the image footprint
    coord = SkyCoord(10, 10, unit="deg", frame="icrs")
    with pytest.warns(DataWarning, match="Cutout footprint does not overlap"):
        with pytest.raises(InvalidQueryError, match="Cube cutout contains no data!"):
            TessCubeCutout(cube_file, coord, 3)


@pytest.mark.parametrize(
    "px_x, px_y",
    [
        (-4, 5),  # ymax <= 0 (negative slice bug)
        (5, -4),  # xmax <= 0
        (14, 5),  # ymin >= ymax_cube
        (5, 14),  # xmin >= xmax_cube
    ],
)
def test_tess_cube_cutout_off_edge_convergent_wcs(cube_file: Path, cube_wcs: WCS, px_x: int, px_y: int):
    """Test that a cutout just off each edge of a cube file (where WCS still converges) raises a warning and error."""
    coord: SkyCoord = cube_wcs.pixel_to_world(px_x, px_y)
    with pytest.warns(DataWarning) as record:
        with pytest.raises(InvalidQueryError) as exc_info:
            TessCubeCutout([cube_file], coord, 4, threads=1)
    assert any("Cutout footprint does not overlap" in str(w.message) for w in record)
    assert "Cube cutout contains no data!" in str(exc_info.value)


def test_tess_cube_cutout_not_spoc(cube_file, tmpdir, cutout_size, coordinates):
    # Make a copy of the cube file and modify it to not be SPOC compliant
    with fits.open(cube_file) as hdul:
        # Remove the uncertainty column to make it non-SPOC compliant
        hdul[1].data = hdul[1].data[..., :1]
        modified_cube_file = Path(tmpdir, "modified_cube.fits")
        hdul.writeto(modified_cube_file, overwrite=True)

    # Attempt to make a cutout with the non-SPOC compliant cube file
    with pytest.raises(InvalidInputError, match="Cube must have at least 2 planes"):
        TessCubeCutout(modified_cube_file, coordinates, cutout_size)


def _make_table_data(ctype2_values):
    """Build a minimal cube image-header table (as found in HDU 2 of a cube file) with one
    row per entry in ``ctype2_values``, for use in testing ``CubeCutout.parse_table_wcs``."""

    n_rows = len(ctype2_values)

    columns = [
        fits.Column(name="CTYPE1", format="24A", array=np.full(n_rows, "RA---TAN-SIP")),
        fits.Column(name="CTYPE2", format="24A", array=np.array(ctype2_values)),
        fits.Column(name="CRVAL1", format="D", array=np.full(n_rows, 100.0)),
        fits.Column(name="CRVAL2", format="D", array=np.full(n_rows, 20.0)),
        fits.Column(name="CRPIX1", format="D", array=np.full(n_rows, 10.0)),
        fits.Column(name="CRPIX2", format="D", array=np.full(n_rows, 15.0)),
        fits.Column(name="CDELT1", format="D", array=np.full(n_rows, 1.0)),
        fits.Column(name="CDELT2", format="D", array=np.full(n_rows, 1.0)),
        fits.Column(name="CUNIT1", format="8A", array=np.full(n_rows, "deg")),
        fits.Column(name="CUNIT2", format="8A", array=np.full(n_rows, "deg")),
        fits.Column(name="FFI_FILE", format="40A", array=np.array([f"ffi_{i}.fits" for i in range(n_rows)])),
    ]

    return fits.BinTableHDU.from_columns(columns).data


def test_parse_table_wcs():
    """Test that parse_table_wcs finds the valid WCS row and builds a matching WCS object."""

    ctype2_values = ["INVALID", "INVALID", "DEC--TAN-SIP", "INVALID", "INVALID"]
    table_data = _make_table_data(ctype2_values)

    table_wcs = TessCubeCutout.parse_table_wcs(table_data, "CTYPE2", "DEC--TAN-SIP")
    assert isinstance(table_wcs, WCS)
    assert (table_wcs.wcs.crval == [100.0, 20.0]).all()
    assert (table_wcs.wcs.crpix == [10.0, 15.0]).all()

    # return_header=True should also give back the header the WCS was built from, including
    # non-WCS columns like FFI_FILE
    table_wcs, wcs_header = TessCubeCutout.parse_table_wcs(table_data, return_header=True)
    assert isinstance(table_wcs, WCS)
    assert wcs_header["FFI_FILE"] == "ffi_2.fits"


def test_parse_table_wcs_walks_outward_from_middle():
    """Test that parse_table_wcs starts at the middle row and wraps around to find a match."""

    # Valid row is before the middle, so the search must wrap around after reaching the end
    ctype2_values = ["DEC--TAN-SIP", "INVALID", "INVALID", "INVALID", "INVALID"]
    table_data = _make_table_data(ctype2_values)

    table_wcs, wcs_header = TessCubeCutout.parse_table_wcs(table_data, return_header=True)
    assert wcs_header["FFI_FILE"] == "ffi_0.fits"


def test_parse_table_wcs_no_valid_row():
    """Test that a NoWcsKeywordsFoundError is raised when no row has valid WCS keywords."""

    ctype2_values = ["INVALID"] * 6
    table_data = _make_table_data(ctype2_values)

    with pytest.raises(NoWcsKeywordsFoundError, match="No FFI rows contain valid WCS keywords."):
        TessCubeCutout.parse_table_wcs(table_data)


def test_cutout_arrays_share_tpf_table_memory(cube_file, coordinates, cutout_size):
    """The image and uncertainty arrays must be views of the TPF table.

    A separate stacked cube kept alongside the table doubles the cutout's resident size.
    """
    cutout = TessCubeCutout(cube_file, coordinates, cutout_size)
    inst = cutout.cutouts[0]
    table = cutout.tpf_cutouts[0][1].data

    assert np.shares_memory(inst.data, table)
    assert np.shares_memory(inst.uncertainty, table)
    assert np.array_equal(inst.data, table["FLUX"])
    assert np.array_equal(inst.uncertainty, table["FLUX_ERR"])
    assert np.all(table["RAW_CNTS"] == -1)
    assert np.all(table["FLUX_BKG"] == 0)
    assert np.all(table["FLUX_BKG_ERR"] == 0)


def test_tess_cube_cutout_no_reference_cycle(cube_file, coordinates, cutout_size):
    """Ensure TessCubeCutout is freed by refcounting without cyclic GC."""

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        cutout = TessCubeCutout(cube_file, coordinates, cutout_size)
        ref = weakref.ref(cutout)
        del cutout
        assert ref() is None
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("size", [1, 2, 3, 11])
@pytest.mark.parametrize("crval", [(100.0, 10.0), (0.0, 10.0), (0.0, -90.0)])
def test_cutout_wcs_accuracy(tmp_path, crval, size):
    """The linear cutout WCS agrees with the FFI WCS for small cutouts, across RA = 0 and at the celestial pole."""
    ffi_files = create_test_ffis(50, 2, dir_name=tmp_path)
    for file in ffi_files:
        with fits.open(file, mode="update") as hdul:
            for hdu in hdul[1:]:
                hdu.header.update({"CRVAL1": crval[0], "CRVAL2": crval[1], "CRPIX1": 25.0, "CRPIX2": 25.0})
    cube_file = CubeFactory().make_cube(ffi_files, tmp_path / "cube.fits", verbose=False)
    ffi_wcs = TessCubeCutout.parse_table_wcs(fits.getdata(cube_file, 2))

    cutout = TessCubeCutout(cube_file, ffi_wcs.pixel_to_world(24.7, 23.6), size).cutouts[0]
    yy, xx = np.mgrid[0:size, 0:size]
    expected = ffi_wcs.pixel_to_world(xx + cutout.cutout_lims[0, 0], yy + cutout.cutout_lims[1, 0])
    assert expected.separation(cutout.wcs.pixel_to_world(xx, yy)).arcsec.max() < 0.1
    # The pixel scale is right as well
    area = abs(np.linalg.det(cutout.wcs.pixel_scale_matrix))
    assert np.isclose(area, abs(np.linalg.det(ffi_wcs.pixel_scale_matrix)), rtol=1e-2)


def test_tess_cube_cutout_ffi_file_names(tmp_path):
    """The complete names of the FFIs are in the cutout, their usual length is 44 characters."""
    basename = "tess20182061929{:02d}-s0001-4-2-0120-s_ffic.fits"
    ffi_files = create_test_ffis(10, 2, dir_name=tmp_path, basename=basename)
    cube_file = CubeFactory().make_cube(ffi_files, tmp_path / "my_ice-cube.fits", verbose=False)
    wcs = TessCubeCutout.parse_table_wcs(fits.getdata(cube_file, 2))

    cutout = TessCubeCutout(cube_file, wcs.pixel_to_world(5, 5), 3)
    assert list(cutout.tpf_cutouts[0][1].data["FFI_FILE"]) == [Path(file).name for file in ffi_files]
    assert cutout.tpf_cutouts[0][1].columns["FFI_FILE"].unit is None
    # Only the suffix "-cube" is removed from the file name
    assert Path(cutout.write_as_tpf(tmp_path)[0]).name.startswith("my_ice_")


def test_tess_cube_cutout_coordinate_frame(cube_file, coordinates, cutout_size):
    """Coordinates in any frame are accepted."""
    expected = TessCubeCutout(cube_file, coordinates, cutout_size)
    cutout = TessCubeCutout(cube_file, SkyCoord(coordinates, unit="deg").galactic, cutout_size)
    assert np.array_equal(cutout.cutouts[0].data, expected.cutouts[0].data)
    assert np.isclose(cutout.tpf_cutouts[0][0].header["RA_OBJ"], expected.tpf_cutouts[0][0].header["RA_OBJ"])
