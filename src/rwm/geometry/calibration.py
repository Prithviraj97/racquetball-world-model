"""
Camera-to-court calibration (weeks 1-2).

Will hold the 3D-3D rigid registration (Kabsch/Umeyama) between measured
court landmarks and their depth-derived camera-frame coordinates, producing
the (R, t) transform that lets every downstream module work in the court's
world frame instead of the camera's.

Not started yet.
"""
