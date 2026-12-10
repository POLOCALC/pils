"""Find flights (their metadata and raw data folders) by walking the data folder.

Examples
--------
>>> from pils.loader import PathLoader
>>> loader = PathLoader("/mnt/data/POLOCALC")
>>> flight = loader.load_single_flight(flight_name="flight_20251208_1506")
"""

from datetime import UTC
from pathlib import Path
from typing import Any

from pils.integrations.stout import layout
from pils.utils.logging_config import get_logger

logger = get_logger(__name__)


class PathLoader:
    """
    Find flights in the data folder (STOUT's layout), without the database.

    Attributes
    ----------
    base_data_path : Optional[Path]
        Base path where all campaign data is stored
    """

    def __init__(self, base_data_path: str | Path | None):
        """
        Initialize the PathLoader.

        Parameters
        ----------
        base_data_path : Union[str, Path, None]
            Base path for data storage. Accepts string or Path object.
        """
        self.base_data_path: Path | None = (
            Path(base_data_path) if base_data_path is not None else None
        )

    def load_all_flights(self) -> list[dict[str, Any]]:
        """
        Load all flights from all campaigns.

        Returns
        -------
        List[Dict[str, Any]]
            List of flight dictionaries containing flight metadata and paths.
            Each flight dict includes: flight_id, flight_name, campaign_id,
            takeoff_datetime, landing_datetime, and folder paths.
        """
        logger.info("Loading all flights from all campaigns...")

        flights: list[dict[str, Any]] = []
        if self.base_data_path is None:
            logger.warning("Base data path not set")
            return flights
        # campaigns/ and field_tests/ alike (STOUT's layout): campaign -> day -> flight
        for campaign_folder, date_folder, flight_path in layout.flight_folders(
            self.base_data_path
        ):
            flight_dict = self._build_flight_dict_from_filesystem(
                Path(campaign_folder).name, date_folder, flight_path.name, flight_path
            )
            if flight_dict:
                flight_dict["campaign_folder"] = campaign_folder
                flights.append(flight_dict)

        logger.info(f"Loaded {len(flights)} flights from filesystem")
        return flights

    def load_all_campaign_flights(
        self, campaign_name: str | None = None, campaign_id=None
    ) -> list[dict[str, Any]]:
        """
        Load all flights for a specific campaign.

        Parameters
        ----------
        campaign_name : Optional[str]
            Campaign name to filter flights by.
        campaign_id : Optional[str]
            Unused, reserved for future use.

        Returns
        -------
        List[Dict[str, Any]]
            List of flight dictionaries for the given campaign,
            or empty list if none found.
        """
        if not campaign_name:
            raise ValueError("campaign_name must be provided")

        logger.info(f"Loading all campaign flights: campaign_name={campaign_name}")

        all_flights = self.load_all_flights()

        campaign_flights = [
            flight
            for flight in all_flights
            if flight.get("campaign_name") == campaign_name
        ]

        logger.info(
            f"Found {len(campaign_flights)} flights for campaign '{campaign_name}'"
        )
        return campaign_flights

    def load_single_flight(
        self, flight_id: str | None = None, flight_name: str | None = None
    ) -> dict[str, Any] | None:
        """
        Load data for a single flight.

        Parameters
        ----------
        flight_id : Optional[str]
            Flight ID to load
        flight_name : Optional[str]
            Flight name to load (alternative to flight_id)

        Returns
        -------
        Optional[Dict[str, Any]]
            Flight dictionary with metadata and paths, or None if not found.
        """
        if not flight_id and not flight_name:
            raise ValueError("Either flight_id or flight_name must be provided")

        logger.info(
            f"Loading single flight: flight_id={flight_id}, flight_name={flight_name}"
        )

        all_flights = self.load_all_flights()

        for flight in all_flights:
            if flight_id and flight.get("flight_id") == flight_id:
                return flight
            if flight_name and flight.get("flight_name") == flight_name:
                return flight

        return None

    def _build_flight_dict_from_filesystem(
        self, campaign_name: str, date_folder: str, flight_name: str, flight_path: Path
    ) -> dict[str, Any] | None:
        """Build flight dictionary from filesystem structure."""
        try:
            # Extract date from folder name (YYYYMMDD format)
            takeoff_date = layout.takeoff_from_name(flight_name).replace(tzinfo=UTC)
            drone, aux = layout.RAW_FOLDERS

            return {
                "campaign_name": campaign_name,
                "flight_name": flight_name,
                "flight_date": date_folder,
                "takeoff_datetime": takeoff_date.isoformat(),
                "landing_datetime": takeoff_date.isoformat(),  # Not available from filesystem
                "drone_data_folder_path": str(flight_path / drone),
                "aux_data_folder_path": str(flight_path / aux),
                "processed_data_folder_path": str(flight_path / layout.PROC_FOLDER),
            }
        except ValueError as e:  # not a flight folder's name
            logger.warning(
                f"Could not build flight dict for {flight_name} {flight_path}: {e}"
            )
            return None
