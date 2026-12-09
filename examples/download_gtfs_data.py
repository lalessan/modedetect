"""Download historical GTFS feeds for a city using the Transitland API.

GTFS data is optional but improves classification accuracy, especially
for distinguishing public transit modes (bus, metro, train, tram).

Requirements:
    pip install modedetect[gtfs]

You need a free Transitland API key: https://www.transit.land/

Usage:
    # Set your API key
    export TRANSITLAND_API_KEY=your_key_here

    # Download quarterly GTFS for Copenhagen, 2024
    python download_gtfs_data.py

    # Then use the data in modedetect:
    #   config = ModeDetectConfig(gtfs_dir=Path("data/gtfs/copenhagen/"))
"""

import logging
from pathlib import Path

from modedetect.data import download_gtfs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

if __name__ == "__main__":
    manifest = download_gtfs(
        output_dir=Path("data/gtfs/copenhagen/"),
        city="copenhagen",
        start="2024-01",
        end="2024-12",
        cadence="quarterly",
    )

    print(f"\nDownloaded {sum(len(f['versions']) for f in manifest['feeds'])} "
          f"GTFS archives from {len(manifest['feeds'])} feeds")
    print(f"Feeds: {[f['feed_name'] for f in manifest['feeds']]}")
