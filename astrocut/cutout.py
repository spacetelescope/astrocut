import io
import warnings
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Tuple, Union

import asdf
import astropy.units as u
import numpy as np
from astropy import wcs
from astropy.coordinates import SkyCoord
from astropy.io import fits
from s3path import S3Path

from astrocut.exceptions import InputWarning, InvalidInputError, InvalidQueryError

from . import log
from .utils.utils import _handle_verbose


class BaseCutout(ABC):
    """
    Abstract base class for cutouts.
    """

    def __init__(self, verbose: bool = False):
        # Log messages according to verbosity
        _handle_verbose(verbose)
        self._verbose = verbose


class Cutout(BaseCutout, ABC):
    """
    Abstract class for creating cutouts. This class defines attributes and methods that are common to all
    cutout classes.

    Parameters
    ----------
    input_files : list
        List of input image files.
    coordinates : str | `~astropy.coordinates.SkyCoord`
        Coordinates of the center of the cutout.
    cutout_size : int | array | list | tuple | `~astropy.units.Quantity`
        Size of the cutout array.
    fill_value : int | float
        Value to fill the cutout with if the cutout is outside the image.
    limit_rounding_method : str
        Method to use for rounding the cutout limits. Options are 'round', 'ceil', and 'floor'.
    verbose : bool
        If True, log messages are printed to the console.

    Methods
    -------
    cutout()
        Generate the cutouts.
    """

    def __init__(
        self,
        input_files: List[Union[str, Path, S3Path]],
        coordinates: Union[SkyCoord, str, List[Union[SkyCoord, str]]],
        cutout_size: Union[int, np.ndarray, u.Quantity, List[int], Tuple[int]] = 25,
        fill_value: Union[int, float] = np.nan,
        limit_rounding_method: str = "round",
        verbose: bool = False,
    ):
        super().__init__(verbose=verbose)

        # Ensure that input files are in a list
        if isinstance(input_files, str) or isinstance(input_files, Path):
            input_files = [input_files]
        # S3Path objects are opened by their URI, their string form looks like a local path
        input_files = [file.as_uri() if isinstance(file, S3Path) else file for file in input_files]
        self._input_files = input_files

        # Get coordinates as a SkyCoord object
        coordinates = self._normalize_coordinates_input(coordinates)
        if len(coordinates) == 0:
            raise InvalidInputError("At least one coordinate must be provided.")
        self._coordinates = [
            SkyCoord(coord, unit="deg") if not isinstance(coord, SkyCoord) else coord for coord in coordinates
        ]
        log.debug("Coordinates: %s", self._coordinates)

        # Turning the cutout size into an array of two values
        self._cutout_size = self.parse_size_input(cutout_size)
        log.debug("Cutout size: %s", self._cutout_size)

        # Assigning other attributes
        valid_rounding = ["round", "ceil", "floor"]
        if not isinstance(limit_rounding_method, str) or limit_rounding_method.lower() not in valid_rounding:
            raise InvalidInputError(
                f"Limit rounding method {limit_rounding_method} is not recognized. "
                "Valid options are {valid_rounding}."
            )
        self._limit_rounding_method = limit_rounding_method

        # Assign the rounding function based on the limit rounding method
        rounding_funcs = {"round": np.round, "ceil": np.ceil, "floor": np.floor}
        self.round_func = rounding_funcs[self._limit_rounding_method]

        if not isinstance(fill_value, int) and not isinstance(fill_value, float):
            raise InvalidInputError("Fill value must be an integer or a float.")
        self._fill_value = fill_value

        self._verbose = verbose

        # Initialize cutout dictionary
        self.cutouts_by_file = {}

    @staticmethod
    def _normalize_coordinates_input(
        coordinates: Union[SkyCoord, str, List[Union[SkyCoord, str]], Tuple[Union[SkyCoord, str], ...]],
    ) -> List[Union[SkyCoord, str]]:
        """
        Normalize coordinate inputs into a flat list.

        Array-valued ``SkyCoord`` inputs are expanded into scalar coordinates so
        workflows that provide one ``SkyCoord`` with many rows are handled the
        same as a list of scalar coordinates.
        """
        if isinstance(coordinates, (list, tuple)):
            raw_coords = list(coordinates)
        else:
            raw_coords = [coordinates]

        normalized_coords: List[Union[SkyCoord, str]] = []
        for coord in raw_coords:
            if isinstance(coord, SkyCoord) and not coord.isscalar:
                normalized_coords.extend(list(coord))
            else:
                normalized_coords.append(coord)

        return normalized_coords

    def _get_cutout_limits(self, coordinates: SkyCoord, img_wcs: wcs.WCS) -> np.ndarray:
        """
        Returns the x and y pixel limits for the cutout.

        Note: This function does no bounds checking, so the returned limits are not
            guaranteed to overlap the original image.

        Parameters
        ----------
        coordinates : `~astropy.coordinates.SkyCoord`
            The coordinates of the center of the cutout.
        img_wcs : `~astropy.wcs.WCS`
            The WCS for the image or cube that the cutout is being cut from.

        Returns
        -------
        response : `numpy.array`
            The cutout pixel limits in an array of the form [[xmin,xmax],[ymin,ymax]]
        """
        # Calculate pixel corresponding to coordinate
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                center_pixel = coordinates.to_pixel(img_wcs)
        except wcs.NoConvergence:  # If wcs can't converge, center coordinate is far from the footprint
            raise InvalidQueryError("Cutout location is not in image footprint!")

        # We may get nans without a NoConvergence error
        if np.isnan(center_pixel).any():
            raise InvalidQueryError("Cutout location is not in image footprint!")

        lims = np.zeros((2, 2), dtype=int)
        for axis, size in enumerate(self._cutout_size):
            if not isinstance(size, u.Quantity):  # assume pixels
                dim = size / 2
            elif size.unit == u.pixel:  # also pixels
                dim = size.value / 2
            elif size.unit.physical_type == "angle":  # angular size
                pixel_scale = u.Quantity(wcs.utils.proj_plane_pixel_scales(img_wcs)[axis], img_wcs.wcs.cunit[axis])
                dim = (size / pixel_scale).decompose() / 2
            else:
                raise InvalidInputError(f"Cutout size unit {size.unit.aliases[0]} is not supported.")

            # Round the limits according to the requested method
            lims[axis, 0] = int(self.round_func(center_pixel[axis] - dim))
            lims[axis, 1] = int(self.round_func(center_pixel[axis] + dim))

            # The case where the requested area is so small it rounds to zero
            if lims[axis, 0] == lims[axis, 1]:
                lims[axis, 0] = int(np.floor(center_pixel[axis]))
                lims[axis, 1] = lims[axis, 0] + 1
        return lims

    def _make_cutout_filename(
        self,
        file_stem: str,
        coordinates: SkyCoord,
        legacy_filenames: bool = False,
        cutout_lims: Optional[np.ndarray] = None,
    ) -> str:
        """
        Create a cutout filename based on a file stem, coordinates, and cutout size.

        Parameters
        ----------
        file_stem : str
            The stem of the input file to use in the cutout filename.
        coordinates : `~astropy.coordinates.SkyCoord`
            The coordinates of the cutout center.
        legacy_filenames : bool
            If True, use the astrocut 0.11.1 format: 6-decimal RA/Dec and the integer pixel
            window from ``cutout_lims`` (``<width>x<height>``). Default is False, which uses
            7-decimal RA/Dec and the requested size (``<ny>-x-<nx>``, including units).
        cutout_lims : `~numpy.ndarray`, optional
            Pixel limits ``[[xmin, xmax], [ymin, ymax]]``. Required when ``legacy_filenames``
            is True.

        Returns
        -------
        filename : str
            The generated cutout filename.
        """
        ra = coordinates.ra.value
        dec = coordinates.dec.value
        if legacy_filenames:
            if cutout_lims is None:
                raise InvalidInputError("Cutout limits are required when using legacy filenames.")
            width = int(cutout_lims[0, 1] - cutout_lims[0, 0])
            height = int(cutout_lims[1, 1] - cutout_lims[1, 0])
            return f"{file_stem}_{float(ra):.6f}_{float(dec):.6f}_{width}x{height}_astrocut.fits"

        ny = str(self._cutout_size[0]).replace(" ", "")
        nx = str(self._cutout_size[1]).replace(" ", "")
        return f"{file_stem}_{ra:.7f}_{dec:.7f}_{ny}-x-{nx}_astrocut.fits"

    def _obj_to_bytes(self, obj: Union[fits.HDUList, asdf.AsdfFile]) -> bytes:
        """
        Convert a supported object into bytes for writing into a zip stream.

        Parameters
        ----------
        obj : `astropy.io.fits.HDUList` | `asdf.AsdfFile`
            The object to convert to bytes.

        Returns
        -------
        bytes
            The byte representation of the object.
        """
        # HDUList to bytes
        if isinstance(obj, fits.HDUList):
            buf = io.BytesIO()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", fits.verify.VerifyWarning)
                obj.writeto(buf, overwrite=True, checksum=True)
        # `AsdfFile` to bytes
        elif isinstance(obj, asdf.AsdfFile):
            buf = io.BytesIO()
            obj.write_to(buf)
        else:
            raise TypeError("Unsupported payload type for zip entry. Expected `HDUList` or `AsdfFile`.")

        return buf.getvalue()

    def _write_cutouts_to_zip(
        self,
        output_dir: Union[str, Path] = ".",
        filename: Optional[Union[str, Path]] = None,
        coordinates: Optional[SkyCoord] = None,
        build_entries: Optional[Callable[[], Iterable[Tuple[str, Any]]]] = None,
    ) -> str:
        """
        Create a zip archive containing all cutout files without writing intermediate files.

        Parameters
        ----------
        output_dir : str | Path, optional
            Directory where the zip will be created. Default '.'
        filename : str | Path | None, optional
            'astrocut_{ra}_{dec}_{size}.zip'. If not provided, defaults to
            'astrocut_{ra}_{dec}_{size}.zip'. If provided without a '.zip' suffix,
            the suffix is added automatically.
        coordinates : `~astropy.coordinates.SkyCoord`
            The coordinates of the cutout center.
        build_entries : callable -> iterable of (arcname, payload), optional
            Function that yields entries lazily. Useful to build streams on demand.

        Returns
        -------
        str
            Path to the created zip file.
        """
        # Resolve zip path and ensure directory exists
        if filename is None:
            if coordinates is None:
                filename = "astrocut.zip"
            else:
                filename = "astrocut_{:.7f}_{:.7f}_{}-x-{}.zip".format(
                    coordinates.ra.value,
                    coordinates.dec.value,
                    str(self._cutout_size[0]).replace(" ", ""),
                    str(self._cutout_size[1]).replace(" ", ""),
                )
        filename = Path(filename)
        if filename.suffix.lower() != ".zip":
            filename = filename.with_suffix(".zip")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        zip_path = filename if filename.is_absolute() else output_dir / filename

        # Stream entries directly into the zip
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, payload in build_entries():
                data = self._obj_to_bytes(payload)
                zf.writestr(arcname, data)

        return zip_path.as_posix()

    @staticmethod
    def parse_size_input(cutout_size, *, allow_zero: bool = False) -> np.ndarray:
        """
        Makes the given cutout size into a length 2 array.

        Parameters
        ----------
        cutout_size : int, array-like, `~astropy.units.Quantity`
            The size of the cutout array. If ``cutout_size`` is a scalar number or a scalar
            `~astropy.units.Quantity`, then a square cutout of ``cutout_size`` will be created.
            If ``cutout_size`` has two elements, they should be in ``(ny, nx)`` order.  Scalar numbers
            in ``cutout_size`` are assumed to be in units of pixels. `~astropy.units.Quantity` objects
            must be in pixel or angular units.
        allow_zero : bool, optional
            If True, allows cutout dimensions to be zero. Default is False.

        Returns
        -------
        response : array
            Length two cutout size array, in the form [ny, nx].
        """

        # Making size into an array [ny, nx]
        if np.isscalar(cutout_size):
            cutout_size = np.repeat(cutout_size, 2)

        if isinstance(cutout_size, u.Quantity):
            cutout_size = np.atleast_1d(cutout_size)
            if len(cutout_size) == 1:
                cutout_size = np.repeat(cutout_size, 2)

        if len(cutout_size) > 2:
            warnings.warn("Too many dimensions in cutout size, only the first two will be used.", InputWarning)
            cutout_size = cutout_size[:2]

        for dim in cutout_size:
            # Raise error if either dimension is not a positive number
            if dim < 0 or (not allow_zero and dim == 0):
                raise InvalidInputError(
                    "Cutout size dimensions must be greater than zero. "
                    f"Provided size: ({cutout_size[0]}, {cutout_size[1]})"
                )

            # Raise error if either dimension is not an pixel or angular Quantity
            if isinstance(dim, u.Quantity) and dim.unit != u.pixel and dim.unit.physical_type != "angle":
                raise InvalidInputError(f"Cutout size unit {dim.unit.aliases[0]} is not supported.")

        return cutout_size

    @abstractmethod
    def cutout(self):
        """
        Generate the cutout(s).

        This method is abstract and should be defined in subclasses.
        """
        raise NotImplementedError("Subclasses must implement this method.")
