# Lets `pytest` find the packages without colcon.
import sys, os
here = os.path.dirname(__file__)
for pkg in ('cup_perception', 'cup_manipulation'):
    sys.path.insert(0, os.path.join(here, 'src', pkg))
