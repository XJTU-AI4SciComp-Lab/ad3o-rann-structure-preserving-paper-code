"""AD3O logarithmic lifting.

The logarithmic potential is generated here; multiplication by a supplied
boundary Q jet is an explicit Leibniz product. The processor only consumes
the resulting derivative jet and does not know about Q.
"""
from qjet import product, log_distance_jet_2d
METHOD = "AD3O-log-grad"

def log_feature_jet(points, sources, order=3):
    return log_distance_jet_2d(points, sources, order)

def lift(qjet, feature_jet, order=2):
    return product(qjet, feature_jet, order)
