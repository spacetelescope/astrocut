Unreleased
-----------

- Bugfix so ``Cutout`` classes and ``ra_dec_crossmatch`` convert non-ICRS ``SkyCoord`` inputs (such as Galactic coordinates) to ICRS instead of raising ``AttributeError``. [#224]
- Bugfix in ``TessCubeCutout`` to preserve the full ``FFI_FILE`` column format without a ``pixel`` unit, use ``removesuffix("-cube")`` instead of ``rstrip("-cube")`` for output filenames, and map ``2CDLT`` to ``CDELT2``. [#224]
- Bugfix so ``CubeCutout`` fits the linear cutout WCS in the tangent plane around the cutout center (with a 1-pixel border for 1-pixel axes), fixing inaccurate WCS solutions for 1-2 pixel cutouts, 3-pixel cutouts across RA = 0, and cutouts near the celestial poles. [#224]
- Bugfix so ``WCS_MSEP`` and ``WCS_SIG`` in cube cutout headers measure residuals against the full FFI WCS rather than always reporting zero. [#224]
- Bugfix so ``ra_dec_crossmatch`` / ``_crossmatch_polygon`` computes cutout search-box corners using spherical sky offsets instead of raw RA offsets, preventing missed overlapping CCDs at non-zero declinations. [#224]
- Fixed the GWCS alignment and dimensions of ASDF cutouts that extend beyond detector edges. [#221]
- Bugfix so cube cutouts raise a warning and error when the cutout footprint does not overlap with the cube data. [#220]
- Bugfix so moving-target cutouts no longer keep full-size extra copies of each footprint while building the TPF and centering on the path. [#216]
- Bugfix so cube cutouts release memory when dropped by breaking the ``CubeCutoutInstance`` parent reference cycle. [#214]

Breaking Changes
^^^^^^^^^^^^^^^^

- Removed support for Python 3.10. [#217]
- ``FITSCutout`` cutout objects are now ``astropy.nddata.Cutout2D`` instances rather than custom ``CutoutInstance`` objects.
  The new ``Cutout2D`` objects provide all of the attributes of the previous ``CutoutInstance`` objects but are fully
  compatible with ``astropy.nddata`` and its associated utilities. [#222]


1.5.0 (2026-11-12)
-------------------

- Bugfix so that WCS columns are properly added to the PIXELS header of TESS cube cutouts. [#211]
- Added support for ``stretch_kwargs`` in ``get_image_cutouts`` and ``write_as_img`` methods to control image
  normalization and stretching [#209].
- Improved ``FITSCutout`` handling of Pan-STARRS FITS data: scaled images are opened without memory mapping,
  missing ``DATE-OBS`` values are derived from ``MJD-OBS`` and vice versa, original image filename in cutout
  header falls back to the original image's filename if not already present, and asinh-linearized cutouts no
  longer retain scaling keywords [#208].
- Added ``allow_empty`` to ``ASDFCutout`` and ``asdf_cut`` to optionally retain cutouts whose pixels are all
  zero and/or NaN. These cutouts have ``empty=True`` in their ASDF metadata and ``EMPTY=True`` in the cutout
  extension header when written as FITS. Default behavior is unchanged. [#207]


1.4.0 (2026-10-07)
-------------------
- Added default values for ``wcs_axes_keyword`` and ``wcs_axes_value`` in ``TessCubeCutout.parse_table_wcs`` [#205].
- Added ``allow_empty`` to ``FITSCutout`` and ``fits_cut`` to optionally retain all-zero or
  all-NaN cutouts with ``EMPTY=True`` in their FITS headers. Default behavior is unchanged [#204].
- ``legacy_filenames=True`` now uses the astrocut 0.11.1 filename: 6-decimal RA/Dec and the
  integer pixel window (``<width>x<height>``) and pixel ``Quantity`` sizes are not included. [#203]
- Extend the ASDF cutout workflow to accept multiple target coordinates and to expose downstream cutout products in
  an ``astropy.table.Table`` object with columns for input file, coordinate, and cutout object. [#196]
- ``RomanSpectralSubset`` class now returns spectral subsets in memory as an `~astropy.table.Table` with columns for
  source ID(s), input file(s), and the corresponding subset. [#198]
- Update the ``wcsinfo`` section of the ASDF metadata dictionary to reflect the cutout's spatial extent and local WCS properties
  when creating full cutouts from ASDF images. [#199]
- ``FITSCutout`` now detects the ``BSOFTEN``/``BOFFSET`` header keywords used by Pan-STARRS stack images to
  encode asinh ("luptitude") flux scaling, and converts cutout pixel data to standard linear flux. Images
  without these keywords (e.g. Pan-STARRS single-epoch warp images) are left unchanged. [#200]
- Added ``utils.modernize_wcs_keywords`` to convert archaic AIPS-style WCS transformation matrix
  keywords (e.g. ``PC001001``) to their modern equivalents (e.g. ``PC1_1``) before parsing a header's WCS.
  ``FITSCutout`` now applies this conversion so cutout headers no longer contain a confusing mix of archaic
  and modern WCS matrix keywords. [#200]


1.3.0 (2026-09-02)
-------------------

- Added ``fsspec_kwargs`` parameter to ``FITSCutout`` to pass through to ``s3fs`` for cloud-hosted files. [#177]
- New ``RomanSpectralSubset`` class for creating spectral subsets from Roman Space Telescope ASDF data. [#179]
- Added ``flip_orientation`` parameter to ``get_image_cutouts`` and ``write_as_img`` methods in ``FITSCutout`` and ``ASDFCutout``
  classes to allow users to flip outputs vertically to match the orientation of the input images. Default is True. [#180]
- Added support for Python 3.14. [#181]
- Bugfix for incorrect handling of cutout shapes for cube-like arrays in ``ASDFCutout`` when cutout sizes are specified in angular units. [#184]
- Bugfix for incorrect data type of fill values in ``ASDFCutout`` when input data is an integer array. [#184]
- The default value of the ``lite`` parameter in the ``ASDFCutout`` class is now True, resulting in cutouts that
  include only the science data and updated world coordinate system by default. [#186]
- Added ``CubeCutout.parse_table_wcs`` static method to build a `~astropy.wcs.WCS` object from a cube's
  image-header table (HDU 2) without needing to construct a full ``CubeCutout``/ ``TessCubeCutout`` instance.
  ``CubeCutout._parse_table_info`` now delegates to this method internally. [#193]
- Added ``legacy_filenames`` parameter to the ``TessCubeCutout.write_as_tpf`` /
  ``write_as_zip``, ``TessFootprintCutout.write_as_tpf`` / ``write_as_zip``, ``cube_cut``,
  ``CutoutFactory.cube_cut``, and ``cube_cut_from_footprint`` methods/functions to allow users
  to opt into the pre-1.2.0 cutout/target pixel file filename format (``<ny>x<nx>`` size separator
  and 6-decimal RA/Dec precision) instead of the current format (``<ny>-x-<nx>`` size separator
  and 7-decimal RA/Dec precision). Default is False. [#194]

Breaking Changes
^^^^^^^^^^^^^^^^

- Removed support for Python 3.8. [#181]
- Removed support for Python 3.9. [#185]
- Remove the ``TicaCubeFactory`` class after deprecation in 1.1.0. [#182]
- Remove the ``product`` parameter from the ``TessCubeCutout`` class, the ``TessFootprintCutout`` class, the ``cube_cut`` function,
  the ``CutoutFactory.cube_cut`` function, and the ``cube_cut_from_footprint`` function after deprecation in 1.1.0. [#182]


1.2.0 (2026-02-04)
-------------------

- Added support in ``ra_dec_crossmatch`` for a cutout size of zero, enabling single-point matching to FFIs that contain
  the specified coordinates. [#166]
- Added ``write_as_zip`` method to ``ASDFCutout``, ``FITSCutout``, ``TessCubeCutout``, and ``TessFootprintCutout`` classes to facilitate
  writing multiple cutouts into a single ZIP archive. [#167]
- Added ``get_tess_sectors`` function to return TESS sector information for sectors whose footprints overlap with
  the given sky coordinates and cutout size. [#168]
- Cutouts of ASDF data in FITS format now include embedded ASDF metadata in an "ASDF" extension within the FITS file for
  Python versions greater than or equal to 3.11. [#170]
- Bugfix for getting the pixel location of given coordinates in ``ASDFCutout``. [#175]

Breaking Changes
^^^^^^^^^^^^^^^^

- Cube cutout filenames now use a hyphen between dimensions (e.g., ``10-x-10`` instead of ``10x10``). They also include unit suffixes when
  users request sizes as an ``astropy.units.Quantity`` object (e.g., ``5arcmin-x-4arcmin`` or ``30arcsec-x-20arcsec``). RA/Dec formatting within
  filenames now uses 7 decimal places (``{:.7f}``) for consistency across classes. These changes may break code that parses filenames or relies on
  old glob patterns. [#167]

  Migration:

  - Update glob patterns from ``*_<ra>_<dec>_<ny>x<nx>_astrocut.fits`` to ``*_<ra>_<dec>_*-x-*_astrocut.fits``.
  - If parsing filenames, switch to flexible regex patterns:

    - RA/Dec: ``_(?P<ra>[-+]?\\d+(?:\\.\\d+)?)_(?P<dec>[-+]?\\d+(?:\\.\\d+)?)_``
    - Dimensions (with optional units): ``(?P<ny>\\d+(?:\\.\\d+)?)(?P<ny_unit>arcsec|arcmin|deg|pixel|pix)?-x-(?P<nx>\\d+(?:\\.\\d+)?)(?P<nx_unit>arcsec|arcmin|deg|pixel|pix)?``
  - Prefer reading RA/Dec, dimensions, and scales from file metadata (FITS headers/WCS) instead of relying on filenames.
  - Example transition:

    - Old: ``..._83.406310_-62.489771_64x64_astrocut.fits``
    - New (no unit - pixels assumed): ``..._83.4063100_-62.4897710_64-x-64_astrocut.fits``
    - New (with units): ``..._83.4063100_-62.4897710_5arcmin-x-4arcmin_astrocut.fits``

  - ASDF cutouts in FITS format now include cutout data in an ``ImageHDU`` extension called "CUTOUT". Code that reads ASDF cutouts from FITS files
    should be updated to access the "CUTOUT" extension for cutout data rather than the "PRIMARY" extension. [#170]


1.1.0 (2025-09-15)
------------------

- Bugfix for transposed GWCS bounding box for ASDF cutouts. [#160]
- Bugfix to correct ``array_shape`` and ``pixel_shape`` for GWCS objects. [#160]
- By default, ``ASDFCutout`` makes cutouts of all arrays in the input file (e.g., data, error, uncertainty, variance, etc.)
  where the last two dimensions match the shape of the science data array. [#158]
- By default, ASDF cutouts now preserve all metadata from the input file. [#158]
- Add ``lite`` parameter to ``ASDFCutout`` to create minimal cutouts with only the science data and updated world coordinate system. [#158]
- Add history entry to ASDF cutouts specifying the cutout shape and center coordinates. [#158]
- Remove TICA (TESS Image Calibration) as an option for the ``product`` parameter in ``TessFootprintCutout``. [#161]
- Deprecate the ``TicaCubeFactory`` class. [#161]
- Deprecate the ``product`` parameter in the ``TessCubeCutout`` class, the ``TessFootprintCutout`` class, the ``cube_cut`` function,
  the ``CutoutFactory.cube_cut`` function, and the ``cube_cut_from_footprint`` function. [#161]


1.0.1 (2025-05-12)
-------------------

- Bugfix so ``ASDFCutout.get_center_pixel`` preserves the GWCS bounding box. [#154]
- Bugfix in ``ASDFCutout`` to use deep copies of data and GWCS to avoid links to original ASDF input.


1.0.0 (2025-04-28)
-------------------

- Introduce generalized cutout architecture with ``Cutout``, ``ImageCutout``, and ``FITSCutout`` classes. [#136]
- Deprecate ``correct_wcs`` parameter in ``fits_cut`` as non-operational. [#136]
- Add ``ASDFCutout`` class as a specialized cutout class for ASDF files. [#137]
- Allow ``ASDFCutout`` and ``asdf_cut`` to accept multiple input files. [#137]
- Deprecated ``output_file`` parameter in ``asdf_cut`` in favor of making outputs from a batch of input files.. [#137]
- Return ASDF cutouts in memory as ``astropy.nddata.Cutout2D`` objects, ``asdf.AsdfFile`` objects, or ``astropy.io.fits.HDUList`` objects. [#137]
- Enable output of ASDF cutouts in image formats. [#137]
- Refactor ``TicaCubeFactory`` to inherit from ``CubeFactory``. [#143]
- Optimize ``CubeFactory._update_info_table`` to open FITS files only once. [#143]
- Add ``TessCubeCutout`` class as a concrete implementation of abstract ``CubeCutout`` with TESS-specific logic. [#146]
- Introduce ``TessCubeCutout.CubeCutoutInstance`` inner class for per-cutout attributes. [#146]
- Enable in-memory output for ``TessCubeCutout`` instances. [#146]
- Add ``TessFootprintCutout`` class as a concrete implementation of abstract ``FootprintCutout`` with TESS-specific logic. [#149]
- Enable in-memory output for ``TessFootprintCutout`` instances. [#149]
- Bugfix so ASDF cutouts store a copy of the cutout data rather than a view into the original data. [#153]


0.12.0 (2025-01-21)
--------------------

- Implement and document ``cube_cut_from_footprint`` function to generate cutouts from TESS image cube files hosted on the S3 cloud. [#127]
- Bugfix to properly catch input TICA product files in ``CubeFactory``. [#129]
- Add a logging framework. [#131]
- Improve performance of FITS image cutouts by using the ``section`` attribute of ``ImageHDU`` objects to access data more efficiently. [#132]
- Bugfix when writing multiple output files to memory in ``fits_cut``. [#132]


0.11.1 (2024-07-31)
--------------------

- ``asdf_cut`` function now accepts `pathlib.Path` and `s3path.S3Path` objects as an input file. [#119]
- Bugfix for accessing private resources on the cloud in the ``asdf_cut`` function. [#121]
- Add ``key``, ``secret``, and ``token`` parameters to ``asdf_cut`` for accessing private S3 buckets. [#124]


0.11.0 (2024-05-28)
--------------------

- Add functionality for creating cutouts from the ASDF file format [#105]
- Update ASDF cutout function to support an `astropy.Quantity` object as input data [#114]
- Return an `astropy.nddata.Cutout2D` object from ASDF cutout function [#114]
- Preserve original cutout shape when requesting an ASDF cutout that is partially outside of image bounds [#115]
- Output ASDF cutout as either a FITS file or an ASDF file [#116]
- Support S3 URI strings as input to ASDF cutout function [#117]
- Drop support for Python 3.8 [#112]


0.10.0 (2023-10-23)
--------------------

- Improve file checking prior to cutout creation to avoid errors [#52]
- Fix broken tests from GitHub Actions CI run [#56]
- Fix error resulting from forward slash in target name [#55]
- MNT: Update codecov-action version to v2 [#53]
- Make cubes out of TICA FFIs [#59]
- Make cutouts out of TICA cubes [#60]
- Fix bug for not catching duplicate ffis [#69]
- Add max_memory arg to update_cube [#71]
- Hotfix for cube_cut checking for valid WCS info [#70]
- Add remote cutout functionality (requires astropy 5.2 or above) [#76]
- Error handling for CubeFactory and TicaCubeFactory [#85]
- Cutout in threadpool [#84]
- Document multithreading enhancement [#86]
- Remove error array dimension from TicaCubeFactory [#87]
- Adapt CutoutFactory to account for error-less TICA Cubes [#88]
- Update .readthedocs.yml with Python 3.11 [#89]
- Update cube and cutout unit tests [#90]
- Update docs to reflect changes in TICA cube format [#93]
- Cloud functionality for astrocut.fits_cut() [#95]
- Use GitHub Actions for publishing new releases to PyPI [#97]
- Update deprecated license_file kwd [#103]


0.9 (2021-08-10)
----------------

- Add cutout combine functionality [#45]


0.8 (2021-07-02)
----------------

- Add moving target cutout functionality [#40]


0.7 (2020-08-19)
----------------

- Add iterative cubing and user selected max memory [#35]


0.6 (2020-05-20)
----------------
- Update wcs fitting to match Astropy (and use Astropy when available) [#29]
- Limit the number of pixels used for WCS fitting to 100 [#30]
- Deprecate drop_after and handle inconsistant wcs keywords automatically [#31]
- Change the memmap access mode from ACCESS_COPY to ACCESS_READ to lower memory usage. [#33]


0.5 (2020-01-13)
----------------
- Adding fits_cut function [#17]
- Doc update (explain time column) [#19]
- Adding img_cut and normalize_img [#21]
- Improve cutout filenames, change minmax_cut to minmax_value [#24]
- Add error handling when reading data raises an exception [#28]

0.4 (2019-06-21)
----------------

- Adding more unit tests and coveralls setup [#11]
- Adding workaround for FFIs with bad WCS info [#12]
- Adding linear WCS approximation for cutouts [#14]


0.3 (2019-05-03)
----------------

- Formatting update. [#5]
- Making the sperture extension use integers. [#6]
- Setting the creator keyword to astrocute. [#7]
- Adding automated testing. [#8]
- Uniform formatting on target pixel file names. [#10]

0.2 (2018-12-05)
----------------

- Improved WCS handling
- Additional TESS keywords
- A handlful of bugfixes


0.1 (2018-10-26)
----------------

- Initial release.  Includes features!
