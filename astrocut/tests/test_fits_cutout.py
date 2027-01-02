import io
import json
import warnings
import zipfile
from os import path
from pathlib import Path
from re import findall
from unittest.mock import patch

import numpy as np
import pytest
from astropy import units as u
from astropy import wcs
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS, FITSFixedWarning
from PIL import Image

from astrocut.fits_cutout import FITSCutout, fits_cut

from .. import __version__
from ..exceptions import DataWarning, InputWarning, InvalidInputError, InvalidQueryError
from .utils_for_test import add_wcs_nosip_keywords, create_test_imgs


# Fixture to create test images
@pytest.fixture
def test_images(tmpdir):
    return create_test_imgs(50, 6, dir_name=tmpdir)


# Fixture to create a test image
@pytest.fixture
def test_image_bad_sip(tmpdir):
    return create_test_imgs(50, 1, dir_name=tmpdir, basename="img_badsip_{:04d}.fits", bad_sip_keywords=True)[0]


# Fixture to create a test image with Pan-STARRS-style asinh flux scaling keywords
@pytest.fixture
def test_image_asinh(tmpdir):
    img_path = create_test_imgs(50, 1, dir_name=tmpdir, basename="img_asinh_{:04d}.fits")[0]
    with fits.open(img_path, mode="update") as hdulist:
        # Rescale to a realistic range of asinh-scaled pixel values (avoids overflow in sinh)
        hdulist[0].data = (hdulist[0].data / 250 - 5).astype(np.int16)
        hdulist[0].header["BSOFTEN"] = 87.39592975627
        hdulist[0].header["BOFFSET"] = 2.654963016510
        hdulist[0].header["BLANK"] = 32767
    return img_path


# Fixture to create a test image with archaic AIPS-style PC matrix keywords
@pytest.fixture
def test_image_archaic_wcs(tmpdir):
    img_size = 50
    img = np.arange(img_size * img_size, dtype=np.float32).reshape((img_size, img_size))

    primary_hdu = fits.PrimaryHDU(data=img)
    primary_hdu.header.extend(
        [
            ("WCSAXES", 2, "Number of coordinate axes"),
            ("CRPIX1", img_size / 2, "Pixel coordinate of reference point"),
            ("CRPIX2", img_size / 2, "Pixel coordinate of reference point"),
            ("PC001001", -1.666667e-05, "Coordinate transformation matrix element"),
            ("PC001002", 0.0, "Coordinate transformation matrix element"),
            ("PC002001", 0.0, "Coordinate transformation matrix element"),
            ("PC002002", 1.666667e-05, "Coordinate transformation matrix element"),
            ("CDELT1", 1.0, "[deg] Coordinate increment at reference point"),
            ("CDELT2", 1.0, "[deg] Coordinate increment at reference point"),
            ("CUNIT1", "deg", "Units of coordinate increment and value"),
            ("CUNIT2", "deg", "Units of coordinate increment and value"),
            ("CTYPE1", "RA---TAN", "Right ascension, gnomonic projection"),
            ("CTYPE2", "DEC--TAN", "Declination, gnomonic projection"),
            ("CRVAL1", 150.1163213, "[deg] Coordinate value at reference point"),
            ("CRVAL2", 2.200973097, "[deg] Coordinate value at reference point"),
        ]
    )

    img_path = path.join(tmpdir, "img_archaic_wcs_0000.fits")
    primary_hdu.writeto(img_path, overwrite=True, checksum=True)
    return img_path


# Fixture to return a center coordinate
@pytest.fixture
def center_coord():
    return SkyCoord("150.1163213 2.200973097", unit="deg")


# Fixture to return a cutout size
@pytest.fixture
def cutout_size():
    return 10


def test_fits_cutout_single_outfile(test_images, center_coord, cutout_size, tmpdir):
    # Create cutout with single output file
    cutouts = FITSCutout(test_images, center_coord, cutout_size, single_outfile=True).fits_cutouts

    # Should output a list of objects
    assert isinstance(cutouts, list)
    assert isinstance(cutouts[0], fits.HDUList)
    assert len(cutouts) == 1

    # Check shape of data
    cutout = cutouts[0]
    assert len(cutout) == len(test_images) + 1  # num imgs + primary header
    assert cutout[1].data.shape == (cutout_size, cutout_size)
    assert cutout[1].data.shape == cutout[2].data.shape
    assert cutout[2].data.shape == cutout[3].data.shape
    assert cutout[3].data.shape == cutout[4].data.shape
    assert cutout[4].data.shape == cutout[5].data.shape
    assert cutout[5].data.shape == cutout[6].data.shape

    # Check that data is equal between cutout and original image
    for i, img in enumerate(test_images):
        with fits.open(img) as test_hdu:
            assert np.all(cutout[i + 1].data == test_hdu[0].data[19:29, 19:29])

    # Check WCS and position of center
    cut_wcs = wcs.WCS(cutout[1].header)
    sra, sdec = cut_wcs.all_pix2world(cutout_size / 2, cutout_size / 2, 0)
    assert round(float(sra), 4) == round(center_coord.ra.deg, 4)
    assert round(float(sdec), 4) == round(center_coord.dec.deg, 4)


def test_fits_cutout_adds_date_obs_from_mjd_obs(test_images, center_coord, cutout_size):
    input_file = test_images[0]
    with fits.open(input_file, mode="update") as hdulist:
        hdulist[0].header.pop("DATE-OBS", None)
        hdulist[0].header["MJD-OBS"] = 60000.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cutout = FITSCutout(input_file, center_coord, cutout_size).fits_cutouts[0]

    assert not any(issubclass(item.category, FITSFixedWarning) for item in caught)
    assert cutout[1].header["DATE-OBS"] == Time(60000.0, format="mjd").isot

    with fits.open(input_file) as hdulist:
        assert "DATE-OBS" not in hdulist[0].header


def test_fits_cutout_adds_mjd_obs_from_date_obs(test_images, center_coord, cutout_size):
    input_file = test_images[0]
    date_obs = "2012-03-22T12:02:38.563"
    with fits.open(input_file, mode="update") as hdulist:
        hdulist[0].header["DATE-OBS"] = date_obs
        hdulist[0].header.pop("MJD-OBS", None)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cutout = FITSCutout(input_file, center_coord, cutout_size).fits_cutouts[0]

    assert not any(issubclass(item.category, FITSFixedWarning) for item in caught)
    assert cutout[1].header["MJD-OBS"] == pytest.approx(Time(date_obs).mjd)

    with fits.open(input_file) as hdulist:
        assert "MJD-OBS" not in hdulist[0].header


def test_fits_cutout_multiple_files(tmpdir, test_images, center_coord, cutout_size):
    # Output is multiple files
    cutouts = FITSCutout(test_images, center_coord, cutout_size, single_outfile=False).fits_cutouts

    # Should output a list of objects
    assert isinstance(cutouts, list)
    assert isinstance(cutouts[0], fits.HDUList)
    assert len(cutouts) == len(test_images)

    for i, cutout in enumerate(cutouts):
        cut1 = cutout[1].data

        # Check shape of data
        assert len(cutout) == 2  # primary header + 1 image
        assert cut1.shape == (cutout_size, cutout_size)

        # Check that data is equal between cutout and original image
        with fits.open(test_images[i]) as test_hdu:
            assert np.all(cut1 == test_hdu[0].data[19:29, 19:29])

        # Check WCS and position of center
        cut_wcs = wcs.WCS(cutout[1].header)
        sra, sdec = cut_wcs.all_pix2world(cutout_size / 2, cutout_size / 2, 0)
        assert round(float(sra), 4) == round(center_coord.ra.deg, 4)
        assert round(float(sdec), 4) == round(center_coord.dec.deg, 4)

    # Test case where output directory does not exist
    new_dir = path.join(tmpdir, "cutout_files")  # non-existing directory to write files to
    cutouts = FITSCutout(test_images[0], center_coord, cutout_size, single_outfile=False)
    paths = cutouts.write_as_fits(output_dir=new_dir)

    assert isinstance(paths, list)
    assert isinstance(paths[0], str)
    assert new_dir in paths[0]
    assert path.exists(new_dir)  # new directory should now exist


def test_fits_cutout_memory_only(test_images, center_coord, cutout_size):
    # Memory only, single file
    nonexisting_dir = "nonexisting"  # non-existing directory to check that no files are written
    cutout_list = FITSCutout(test_images, center_coord, cutout_size, single_outfile=True).fits_cutouts
    assert isinstance(cutout_list, list)
    assert len(cutout_list) == 1
    assert isinstance(cutout_list[0], fits.HDUList)
    assert not path.exists(nonexisting_dir)  # no files should be written

    # Memory only, multiple files
    cutout_list = FITSCutout(test_images, center_coord, cutout_size, single_outfile=False).fits_cutouts
    assert isinstance(cutout_list, list)
    assert len(cutout_list) == len(test_images)
    assert isinstance(cutout_list[0], fits.HDUList)
    assert not path.exists(nonexisting_dir)  # no files should be written


def test_fits_cutout_asinh_linearization(test_image_asinh, center_coord, cutout_size):
    # Pan-STARRS stack images carry BSOFTEN/BOFFSET keywords that indicate asinh flux scaling
    with fits.open(test_image_asinh) as hdulist:
        bsoften = hdulist[0].header["BSOFTEN"]
        boffset = hdulist[0].header["BOFFSET"]
        raw_data = hdulist[0].data[19:29, 19:29]

    cutout = FITSCutout(test_image_asinh, center_coord, cutout_size, single_outfile=True).fits_cutouts[0]
    cutout_data = cutout[1].data

    # Cutout data should be converted from asinh-scaled flux to standard linear flux
    x = raw_data * 0.4 * np.log(10)
    expected = boffset + bsoften * (np.exp(x) - np.exp(-x))
    assert np.allclose(cutout_data, expected)

    # A HISTORY note documents the conversion
    history = [str(card) for card in cutout[1].header.get("HISTORY", [])]
    assert any("asinh" in h.lower() for h in history)

    # Keywords BSOFTEN, BOFFSET, and BLANK should be removed from the cutout header
    assert "BSOFTEN" not in cutout[1].header
    assert "BOFFSET" not in cutout[1].header
    assert "BLANK" not in cutout[1].header


def test_fits_cutout_no_asinh_linearization(test_images, center_coord, cutout_size):
    # Images without BSOFTEN/BOFFSET keywords (e.g. single-epoch warp images) are left untouched
    cutout = FITSCutout(test_images, center_coord, cutout_size, single_outfile=True).fits_cutouts[0]
    assert "HISTORY" not in cutout[1].header


def test_fits_cutout_modernizes_archaic_wcs_keywords(test_image_archaic_wcs, center_coord, cutout_size):
    # Archaic PC00i00j keywords should be replaced by their modern PCi_j equivalents
    cutout = FITSCutout(test_image_archaic_wcs, center_coord, cutout_size, single_outfile=True).fits_cutouts[0]
    header = cutout[1].header

    for archaic_key in ("PC001001", "PC001002", "PC002001", "PC002002"):
        assert archaic_key not in header

    for modern_key in ("PC1_1", "PC1_2", "PC2_1", "PC2_2"):
        assert modern_key in header

    assert header["PC1_1"] == pytest.approx(-1.666667e-05)
    assert header["PC2_2"] == pytest.approx(1.666667e-05)


def test_fits_cutout_return_paths(test_images, center_coord, cutout_size, tmpdir):
    # Return filepath for single output file
    cutout_file = FITSCutout(test_images, center_coord, cutout_size).write_as_fits(
        output_dir=tmpdir, cutout_prefix="prefix"
    )[0]
    assert isinstance(cutout_file, str)
    assert path.exists(cutout_file)
    assert str(tmpdir) in cutout_file
    assert "prefix" in cutout_file
    assert center_coord.ra.to_string(unit="deg", decimal=True) in cutout_file
    assert center_coord.dec.to_string(unit="deg", decimal=True) in cutout_file
    assert "10-x-10" in cutout_file

    # Return list of filepaths for multiple output files
    cutout_files = FITSCutout(test_images, center_coord, cutout_size, single_outfile=False).write_as_fits(
        output_dir=tmpdir
    )
    assert isinstance(cutout_files, list)
    assert len(cutout_files) == len(test_images)
    for i, cutout_file in enumerate(cutout_files):
        assert path.exists(cutout_file)
        assert str(tmpdir) in cutout_file
        assert Path(test_images[i]).stem in cutout_file


def test_fits_cutout_write_to_zip_single(tmpdir, test_images, center_coord, cutout_size):
    # Single-outfile FITS cutout zipped
    cutout = FITSCutout(test_images, center_coord, cutout_size, single_outfile=True)
    zip_path = cutout.write_as_zip(output_dir=tmpdir)
    assert Path(zip_path).exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Expect exactly one FITS entry inside
        names = zf.namelist()
        assert len(names) == 1
        arcname = names[0]
        assert arcname.endswith("_astrocut.fits")
        assert "10-x-10" in arcname
        # Open the FITS from the zip bytes
        data = zf.read(arcname)
        with fits.open(io.BytesIO(data)) as hdul:
            assert isinstance(hdul, fits.HDUList)
            # primary + one extension per input file
            assert len(hdul) == len(test_images) + 1
            assert hdul[1].data.shape == (cutout_size, cutout_size)


def test_fits_cutout_write_to_zip_multiple(tmpdir, test_images, center_coord, cutout_size):
    # Per-file FITS cutouts zipped
    cutout = FITSCutout(test_images, center_coord, cutout_size, single_outfile=False)
    zip_path = cutout.write_as_zip(output_dir=tmpdir)
    assert Path(zip_path).exists()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        # One entry per input file
        assert len(names) == len(test_images)
        # Names should include each input stem and suffix
        stems = [Path(p).stem for p in test_images]
        for name in names:
            assert name.endswith("_astrocut.fits")
            assert any(stem in name for stem in stems)
        # Spot-check opening one member
        data = zf.read(names[0])
        with fits.open(io.BytesIO(data)) as hdul:
            assert len(hdul) == 2
            assert hdul[1].data.shape == (cutout_size, cutout_size)


def test_fits_cutout_off_edge(test_images, cutout_size):
    #  Off the top
    center_coord = SkyCoord("150.1163213 2.2005731", unit="deg")
    cutout = FITSCutout(test_images, center_coord, cutout_size, single_outfile=True).fits_cutouts[0]
    assert isinstance(cutout, fits.HDUList)

    assert len(cutout) == len(test_images) + 1  # num imgs + primary header

    cut1 = cutout[1].data
    assert cut1.shape == (cutout_size, cutout_size)
    assert np.isnan(cut1[: cutout_size // 2, :]).all()

    # Off the bottom
    center_coord = SkyCoord("150.1163213 2.2014", unit="deg")
    cutout = FITSCutout(test_images[0], center_coord, cutout_size).fits_cutouts[0]
    assert np.isnan(cutout[1].data[cutout_size // 2 :, :]).all()

    # Off the left, with integer fill value
    center_coord = SkyCoord("150.11672 2.200973097", unit="deg")
    cutout = FITSCutout(test_images[0], center_coord, cutout_size, fill_value=1).fits_cutouts[0]
    assert np.all(cutout[1].data[:, : cutout_size // 2] == 1)

    # Off the right, with float fill value
    center_coord = SkyCoord("150.11588 2.200973097", unit="deg")
    cutout = FITSCutout(test_images[0], center_coord, cutout_size, fill_value=1.5).fits_cutouts[0]
    assert np.all(cutout[1].data[:, cutout_size // 2 :] == 1.5)

    # Error if unexpected fill value
    with pytest.raises(InvalidInputError, match="Fill value must be an integer or a float."):
        FITSCutout(test_images[0], center_coord, cutout_size, fill_value="invalid")


def test_fits_cutout_cloud():
    # Test single cloud image
    test_s3_uri = "s3://stpubdata/hst/public/j8pu/j8pu0y010/j8pu0y010_drc.fits"
    center_coord = SkyCoord("150.4275416667 2.42155", unit="deg")
    cutout_size = [10, 15]
    with patch("astrocut.fits_cutout.fits.open", wraps=fits.open) as mock_open:
        cutout = FITSCutout(test_s3_uri, center_coord, cutout_size).fits_cutouts[0]
        assert cutout[1].data.shape == (15, 10)
        # Verify fsspec_kwargs was passed with anonymous access
        call_fsspec_kwargs = mock_open.call_args.kwargs["fsspec_kwargs"]
        assert call_fsspec_kwargs["anon"] is True


def test_fits_cutout_cloud_fsspec_kwargs():
    # Test single cloud image with fsspec_kwargs passed through to fits.open
    test_s3_uri = "s3://stpubdata/hst/public/j8pu/j8pu0y010/j8pu0y010_drc.fits"
    center_coord = SkyCoord("150.4275416667 2.42155", unit="deg")
    cutout_size = [10, 15]
    new_default_block_size = 1 * 1024 * 1024
    fsspec_kwargs = {"default_block_size": new_default_block_size}
    with patch("astrocut.fits_cutout.fits.open", wraps=fits.open) as mock_open:
        FITSCutout(test_s3_uri, center_coord, cutout_size, fsspec_kwargs=fsspec_kwargs).fits_cutouts[0]
        # Verify fsspec_kwargs was passed with user's kwargs merged in
        call_fsspec_kwargs = mock_open.call_args.kwargs["fsspec_kwargs"]
        assert call_fsspec_kwargs["anon"] is True
        assert call_fsspec_kwargs["default_block_size"] == new_default_block_size


def test_fits_cutout_rounding(test_images, cutout_size):
    # Rounding normally
    center_coord = SkyCoord("150.1163117 2.200973097", unit="deg")
    cutout = FITSCutout(test_images[0], center_coord, cutout_size).fits_cutouts[0]
    with fits.open(test_images[0]) as test_hdu:
        assert np.all(cutout[1].data == test_hdu[0].data[19:29, 20:30])

        # Rounding to ceiling
        cutout = FITSCutout(test_images[0], center_coord, cutout_size, limit_rounding_method="ceil").fits_cutouts[0]
        assert np.all(cutout[1].data == test_hdu[0].data[20:30, 20:30])

        # Rounding to floor
        cutout = FITSCutout(test_images[0], center_coord, cutout_size, limit_rounding_method="floor").fits_cutouts[0]
        assert np.all(cutout[1].data == test_hdu[0].data[19:29, 19:29])

        # Case that the cutout rounds to zero
        cutout_size = 0.57557495
        cutout = FITSCutout(test_images[0], center_coord, cutout_size, limit_rounding_method="round").fits_cutouts[0]
        assert np.all(cutout[1].data == test_hdu[0].data[24:25, 24:25])


def test_fits_cutout_extension(test_images, center_coord, cutout_size):
    # Add additional extensions to one of the input files
    with fits.open(test_images[0], mode="update") as hdul:
        # Create a copy of first extension
        source_hdu = hdul[0]
        new_hdu = source_hdu.copy()
        hdul.append(new_hdu)
        hdul.append(new_hdu)  # add two copies
        hdul.flush()  # save changes

    # Cutout all extensions
    cutout_list = FITSCutout(test_images[0], center_coord, cutout_size, extension="all").fits_cutouts
    assert len(cutout_list[0]) == 4  # primary header + 3 images

    # Specify a single extension
    cutout_list = FITSCutout(test_images[0], center_coord, cutout_size, extension=2).fits_cutouts
    assert len(cutout_list[0]) == 2  # primary header + 1 image

    # Specify a list of extensions
    cutout_list = FITSCutout(test_images[0], center_coord, cutout_size, extension=[0, 1]).fits_cutouts
    assert len(cutout_list[0]) == 3  # primary header + 2 images

    # Warning if a non-existing extension is specified
    with pytest.warns(DataWarning, match=r"extension\(s\) 3 will be skipped."):
        cutout_list = FITSCutout(test_images[0], center_coord, cutout_size, extension=[1, 3]).fits_cutouts
        assert len(cutout_list[0]) == 2  # primary header + 1 image

    # Remove image data from one of the input files
    with fits.open(test_images[1], mode="update") as hdul:
        primary = hdul[0]
        primary.data = None
        table_data = Table({"col1": [1, 2, 3], "col2": ["a", "b", "c"]})
        table_hdu = fits.BinTableHDU(data=table_data, name="TABLE")
        hdul.append(table_hdu)
        hdul.flush()

    with pytest.warns(DataWarning, match="No image extensions with data found."):
        with pytest.raises(InvalidQueryError, match="Cutout contains no data!"):
            FITSCutout(test_images[1], center_coord, cutout_size)


def test_fits_cutout_not_in_footprint(test_images, cutout_size):
    # Test when the requested cutout is not on the image
    center_coord = SkyCoord("140.1163213 2.2005731", unit="deg")
    with pytest.warns(DataWarning, match="does not overlap"):
        with pytest.warns(DataWarning, match="contains no data, skipping..."):
            with pytest.raises(InvalidQueryError, match="Cutout contains no data!"):
                FITSCutout(test_images, center_coord, cutout_size, single_outfile=True)

    center_coord = SkyCoord("15.1163213 2.2005731", unit="deg")
    with pytest.warns(DataWarning, match="does not overlap"):
        with pytest.warns(DataWarning, match="contains no data, skipping..."):
            with pytest.raises(InvalidQueryError, match="Cutout contains no data!"):
                FITSCutout(test_images, center_coord, cutout_size, single_outfile=True)


def test_fits_cutout_no_data(tmpdir, test_images, cutout_size):
    # Test behavior when some input files contain zeros in cutout footprint
    # Putting zeros into 2 images
    for img in test_images[:2]:
        with fits.open(img, mode="update") as hdu:
            hdu[0].data[:20, :] = 0
            hdu.flush()

    # Single outfile should include empty files as extensions
    center_coord = SkyCoord("150.1163213 2.2007", unit="deg")
    with pytest.warns(DataWarning, match="contains no data, skipping..."):
        cutout = FITSCutout(test_images, center_coord, cutout_size, single_outfile=True).fits_cutouts[0]
    assert len(cutout) == len(test_images) - 1  # 6 images - 2 empty + 1 primary header
    assert ~(cutout[1].data == 0).any()
    assert ~(cutout[2].data == 0).any()
    assert ~(cutout[3].data == 0).any()
    assert ~(cutout[4].data == 0).any()

    # Empty files should not be written to their own file
    with pytest.warns(DataWarning, match="contains no data, skipping..."):
        cutout_files = FITSCutout(test_images, center_coord, cutout_size, single_outfile=False).write_as_fits(
            output_dir=tmpdir
        )
    assert isinstance(cutout_files, list)
    assert len(cutout_files) == len(test_images) - 2

    # Test when all input files contain only zeros in cutout footprint
    # Putting zeros into the rest of the images
    for img in test_images[2:]:
        with fits.open(img, mode="update") as hdu:
            hdu[0].data[:20, :] = 0
            hdu.flush()

    with pytest.warns(DataWarning, match="contains no data, skipping..."):
        with pytest.raises(InvalidQueryError, match="Cutout contains no data!"):
            FITSCutout(test_images, center_coord, cutout_size, single_outfile=True)


@pytest.mark.parametrize("empty_value", [0.0, np.nan])
def test_fits_cutout_allow_empty(test_images, center_coord, cutout_size, empty_value):
    with fits.open(test_images[0], mode="update") as hdul:
        hdul[0].data = np.full(hdul[0].data.shape, empty_value)

    cutout = FITSCutout(test_images[0], center_coord, cutout_size, allow_empty=True)
    assert len(cutout.cutouts_by_file[test_images[0]]) == 1
    assert cutout.fits_cutouts[0][1].header["EMPTY"]
    np.testing.assert_equal(cutout.fits_cutouts[0][1].data, np.full((cutout_size, cutout_size), empty_value))


def test_fits_cut_allow_empty(test_images, center_coord, cutout_size):
    with fits.open(test_images[0], mode="update") as hdul:
        hdul[0].data[:] = 0

    cutouts = fits_cut(test_images[0], center_coord, cutout_size, memory_only=True, allow_empty=True)
    assert len(cutouts) == 1
    assert cutouts[0][1].header["EMPTY"]
    assert (cutouts[0][1].data == 0).all()


def test_fits_cutout_bad_sip(tmpdir, caplog, test_image_bad_sip):
    # Test single image and also conflicting sip keywords
    center_coord = SkyCoord("150.1163213 2.2007", unit="deg")
    cutout_size = [10, 15]
    cutout_file = FITSCutout(test_image_bad_sip, center_coord, cutout_size).write_as_fits(output_dir=tmpdir)[0]
    assert isinstance(cutout_file, str)
    assert "10-x-15" in cutout_file
    with fits.open(cutout_file) as cutout_hdulist:
        assert cutout_hdulist[1].data.shape == (15, 10)

    center_coord = SkyCoord("150.1159 2.2006", unit="deg")
    cutout_size = [10, 15] * u.pixel
    cutout_file = FITSCutout(test_image_bad_sip, center_coord, cutout_size).write_as_fits(output_dir=tmpdir)[0]
    assert isinstance(cutout_file, str)
    assert "10.0pix-x-15.0pix" in cutout_file
    with fits.open(cutout_file) as cutout_hdulist:
        assert cutout_hdulist[1].data.shape == (15, 10)

    cutout_size = [1, 2] * u.arcsec
    cutout_file = FITSCutout(test_image_bad_sip, center_coord, cutout_size, verbose=True).write_as_fits(
        output_dir=tmpdir
    )[0]
    assert isinstance(cutout_file, str)
    assert "1.0arcsec-x-2.0arcsec" in cutout_file
    with fits.open(cutout_file) as cutout_hdulist:
        assert cutout_hdulist[1].data.shape == (33, 17)
    captured = caplog.text
    assert "Original image shape: (50, 50)" in captured
    assert "Image cutout shape: (33, 17)" in captured
    assert "Total time:" in captured

    center_coord = "150.1159 2.2006"
    cutout_size = [10, 15, 20]
    with pytest.warns(InputWarning, match="Too many dimensions in cutout size, only the first two will be used."):
        cutout_file = FITSCutout(test_image_bad_sip, center_coord, cutout_size).write_as_fits(output_dir=tmpdir)[0]
    assert isinstance(cutout_file, str)
    assert "10-x-15" in cutout_file
    assert "x-20" not in cutout_file


def test_fits_cutout_invalid_params(tmpdir, test_images, center_coord, cutout_size):
    # Invalid limit rounding method
    with pytest.raises(InvalidInputError, match="Limit rounding method invalid is not recognized."):
        FITSCutout(test_images, center_coord, cutout_size, limit_rounding_method="invalid")

    # Invalid units for cutout size
    cutout_size = 1 * u.m  # meters are not valid
    with pytest.raises(InvalidInputError, match="Cutout size unit meter is not supported."):
        FITSCutout(test_images, center_coord, cutout_size)


def test_fits_cutout_img_output(tmpdir, test_images, caplog, center_coord, cutout_size):
    # Basic jpg image
    jpg_files = FITSCutout(test_images, center_coord, cutout_size).write_as_img(output_format="jpg", output_dir=tmpdir)
    assert len(jpg_files) == len(test_images)
    with open(jpg_files[0], "rb") as IMGFLE:
        assert IMGFLE.read(3) == b"\xff\xd8\xff"  # JPG

    # Check metadata in JPG file
    with Image.open(jpg_files[0]) as img:
        metadata = json.loads(img.getexif()[270])
    print(metadata)
    assert len(metadata) == 8
    assert metadata["input_file"] == Path(test_images[0]).name
    assert metadata["center_ra_deg"] == center_coord.ra.deg.item()
    assert metadata["center_dec_deg"] == center_coord.dec.deg.item()
    assert metadata["origin"] == "STScI/MAST"
    assert metadata["version"] == __version__
    assert metadata["cutout_size_x_pix"] == cutout_size
    assert metadata["cutout_size_y_pix"] == cutout_size
    assert "pixel_scale_arcsec_per_pix" in metadata

    # Png (single input file, not as list)
    img_files = FITSCutout(test_images[0], center_coord, cutout_size).write_as_img(
        output_format="png", output_dir=tmpdir
    )
    with open(img_files[0], "rb") as IMGFLE:
        assert IMGFLE.read(8) == b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a"  # PNG
    assert len(img_files) == 1

    # Check metadata in PNG file
    with Image.open(img_files[0]) as img:
        metadata = img.info
    assert len(metadata) == 8
    assert metadata["input_file"] == Path(test_images[0]).name
    assert float(metadata["center_ra_deg"]) == center_coord.ra.deg.item()
    assert float(metadata["center_dec_deg"]) == center_coord.dec.deg.item()

    # String coordinates and verbose
    center_coord = "150.1163213 2.200973097"
    jpg_files = FITSCutout(test_images, center_coord, cutout_size, verbose=True).write_as_img(
        output_format="jpg", output_dir=tmpdir
    )
    captured = caplog.text
    assert len(findall("Original image shape", captured)) == 6
    assert "Total time" in captured


def test_fits_cutout_img_color(tmpdir, test_images, center_coord, cutout_size):
    # Color image
    color_jpg = FITSCutout(test_images[:3], center_coord, cutout_size).write_as_img(
        output_format="jpg", colorize=True, output_dir=tmpdir
    )
    img = Image.open(color_jpg)
    metadata = json.loads(img.getexif()[270])
    assert img.mode == "RGB"
    assert len(metadata) == 8
    assert metadata["input_files"] == ", ".join([Path(file).name for file in test_images[:3]])


def test_fits_cutout_img_memory_only(test_images, center_coord, cutout_size):
    # Save black and white image to memory
    cutout = FITSCutout(test_images[0], center_coord, cutout_size)
    imgs = cutout.image_cutouts
    assert isinstance(imgs, list)
    assert len(imgs) == 1
    assert isinstance(imgs[0], Image.Image)
    assert len(imgs[0].info) == 8
    assert imgs[0].info["input_file"] == Path(test_images[0]).name

    # Save color image to memory
    color_cutout = FITSCutout(test_images[:3], center_coord, cutout_size)
    color_imgs = color_cutout.get_image_cutouts(colorize=True)
    assert isinstance(color_imgs, list)
    assert len(color_imgs) == 1
    assert isinstance(color_imgs[0], Image.Image)
    assert len(color_imgs[0].info) == 8
    assert color_imgs[0].info["input_files"] == ", ".join([Path(file).name for file in test_images[:3]])


@pytest.mark.parametrize("colorize", [True, False])
def test_fits_cutout_img_flip(test_images, center_coord, cutout_size, colorize):
    # Test that outputs match input orientation expectations
    input_files = test_images[:3] if colorize else test_images[0]
    cutout = FITSCutout(input_files, center_coord, cutout_size)

    flipped = np.array(cutout.get_image_cutouts(colorize=colorize)[0])
    unflipped = np.array(cutout.get_image_cutouts(colorize=colorize, flip_orientation=False)[0])

    cutout_list = [x for cutout_group in cutout.cutouts_by_file.values() for x in cutout_group]
    if colorize:
        expected_unflipped = np.dstack([FITSCutout.normalize_img(c.data) for c in cutout_list[:3]])
    else:
        expected_unflipped = FITSCutout.normalize_img(cutout_list[0].data)
    expected_flipped = np.flipud(expected_unflipped)

    flipped_to_flipped = np.mean(np.abs(flipped.astype(int) - expected_flipped.astype(int)))
    flipped_to_unflipped = np.mean(np.abs(flipped.astype(int) - expected_unflipped.astype(int)))
    unflipped_to_unflipped = np.mean(np.abs(unflipped.astype(int) - expected_unflipped.astype(int)))
    unflipped_to_flipped = np.mean(np.abs(unflipped.astype(int) - expected_flipped.astype(int)))

    # Default output should match the flipped orientation; opt-out should match unflipped orientation.
    assert flipped_to_flipped < flipped_to_unflipped
    assert flipped_to_flipped < 1
    assert unflipped_to_unflipped < unflipped_to_flipped
    assert unflipped_to_unflipped < 1


def test_fits_cutout_img_errors(tmpdir, test_images, center_coord, cutout_size):
    # Error when too few input images
    with pytest.raises(InvalidInputError):
        FITSCutout(test_images[0], center_coord, cutout_size).get_image_cutouts(colorize=True)

    # Warning when too many input images
    with pytest.warns(InputWarning, match="Too many inputs for a color cutout, only the first three will be used."):
        color_jpg = FITSCutout(test_images, center_coord, cutout_size).write_as_img(colorize=True, output_dir=tmpdir)
    img = Image.open(color_jpg)
    assert img.mode == "RGB"

    # Warning when saving image to unsupported image formats
    with pytest.warns(DataWarning, match="Cutout could not be saved in .blp format"):
        FITSCutout(test_images[0], center_coord, cutout_size).write_as_img(output_format="blp", output_dir=tmpdir)

    with pytest.warns(DataWarning, match="Cutout could not be saved in .mpg format"):
        FITSCutout(test_images[:3], center_coord, cutout_size).write_as_img(
            output_format="mpg", output_dir=tmpdir, colorize=True
        )

    # Invalid stretch error
    with pytest.raises(InvalidInputError, match="Stretch invalid is not recognized."):
        FITSCutout(test_images[0], center_coord, cutout_size).write_as_img(
            stretch="invalid", output_format="png", output_dir=tmpdir
        )

    # Invalid output format
    with pytest.raises(InvalidInputError, match="Output format .invalid is not supported"):
        FITSCutout(test_images[0], center_coord, cutout_size).write_as_img(output_format="invalid", output_dir=tmpdir)

    # Change first input file to be all zeros
    with fits.open(test_images[0], mode="update") as hdu:
        hdu[0].data[:, :] = 0
        hdu.flush()

    # Warning when outputting non-color images
    with pytest.warns(DataWarning, match="contains no data, skipping..."):
        with pytest.raises(InvalidQueryError, match="Cutout contains no data"):
            FITSCutout(test_images[0], center_coord, cutout_size).write_as_img(output_format="png", output_dir=tmpdir)

    # Error when outputting color image
    with pytest.warns(DataWarning, match="contains no data, skipping..."):
        with pytest.raises(InvalidInputError):
            FITSCutout(test_images[:3], center_coord, cutout_size).write_as_img(
                colorize=True, output_format="png", output_dir=tmpdir
            )


def _write_image(path, data, **keywords):
    """Write an image with a simple WCS and return its filename."""
    hdu = fits.ImageHDU(data)
    add_wcs_nosip_keywords(hdu, data.shape[0])
    hdu.header.update(keywords)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    return str(path)


@pytest.mark.parametrize("dtype", ["int16", "uint16", "int32"])
def test_fits_cutout_integer_image_partial_overlap(tmp_path, dtype):
    """Integer images cannot be filled with the default fill value NaN, 0 is used."""
    data = np.arange(1, 2501).reshape(50, 50).astype(dtype)
    file = _write_image(tmp_path / "int.fits", data)
    coord = WCS(fits.getheader(file, 1)).pixel_to_world(0, 25)

    cutout = FITSCutout(file, coord, 5, limit_rounding_method="ceil").fits_cutouts[0][1].data
    assert cutout.dtype.kind == data.dtype.kind
    assert np.array_equal(cutout[:, 2:], data[23:28, :3])
    assert (cutout[:, :2] == 0).all()


def test_fits_cutout_path_input(tmp_path):
    """Path objects are accepted as input, alone or in a list."""
    file = _write_image(tmp_path / "img.fits", np.ones((50, 50), dtype=np.float32))
    coord = WCS(fits.getheader(file, 1)).pixel_to_world(25, 25)
    for input_files in (Path(file), [Path(file)]):
        assert FITSCutout(input_files, coord, 5).fits_cutouts[0][1].data.shape == (5, 5)


@pytest.mark.parametrize("date_obs", ["", "N/A", "14/02/99"])
def test_fits_cutout_nonstandard_date(tmp_path, date_obs):
    """A DATE-OBS value that cannot be parsed does not prevent the cutout."""
    file = _write_image(tmp_path / "img.fits", np.ones((50, 50), dtype=np.float32), **{"DATE-OBS": date_obs})
    coord = WCS(fits.getheader(file, 1)).pixel_to_world(25, 25)
    assert FITSCutout(file, coord, 5).fits_cutouts[0][1].data.shape == (5, 5)


def test_write_as_img_multiple_extensions(tmp_path):
    """One image is written for each extension of each file."""
    rng = np.random.default_rng(0)
    files = []
    for i in range(2):
        hdus = [fits.ImageHDU(rng.random((50, 50)).astype(np.float32)) for _ in range(2)]
        for hdu in hdus:
            add_wcs_nosip_keywords(hdu, 50)
        files.append(str(tmp_path / f"file{i}.fits"))
        fits.HDUList([fits.PrimaryHDU(), *hdus]).writeto(files[-1])
    coord = WCS(fits.getheader(files[0], 1)).pixel_to_world(25, 25)

    cutout = FITSCutout(files, coord, 9, extension="all")
    paths = cutout.write_as_img(output_dir=tmp_path, output_format="png")
    assert [Path(p).name[:5] for p in paths] == ["file0", "file0", "file1", "file1"]
    assert len(set(paths)) == 4
    for out_path, img in zip(paths, cutout.image_cutouts):
        assert np.array_equal(np.array(Image.open(out_path)), np.array(img))
