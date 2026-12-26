"""Groups: the whole table in, one label per photo out.

A group can read the labels of the groups before it.
"""

from photosieve.groups.duplicate import duplicate
from photosieve.groups.motif import motif
from photosieve.groups.place import place
from photosieve.groups.scene import scene
from photosieve.groups.trip import trip

GROUPS = {
    "place": place,
    "trip": trip,
    "motif": motif,
    "scene": scene,
    "duplicate": duplicate,
}
