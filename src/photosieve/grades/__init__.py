"""Grades: the whole table in, one number from 0 to 100 per photo out.

A missing number means that the grade is unknown.
"""

from photosieve.grades.exposure import exposure
from photosieve.grades.eyes import eyes
from photosieve.grades.sharpness import sharpness
from photosieve.grades.smile import smile

GRADES = {
    "sharpness": sharpness,
    "exposure": exposure,
    "eyes": eyes,
    "smile": smile,
}
