"""``python -m pils.weather --out DIR [--cache DIR] [--start D --end D]`` (see :mod:`pils.weather.forecast`)."""

import sys

from pils.weather.forecast import main

sys.exit(main())
