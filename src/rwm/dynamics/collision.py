"""
Closed-form collision solver (weeks 4-6) -- the actual runtime method.

Single-plane case (week 4): analytically solve for the next collision time
under constant gravity, jump to it, apply the restitution response, repeat.
No timestep integration at runtime.

Two-plane corner case (week 5): contact-mechanics-informed (complementarity/
LCP-style) formulation, scoped to two simultaneous planes.

Every result here gets checked against rwm.dynamics.reference_sim before
being trusted -- see tests/test_collision.py once it exists.

Not started yet.
"""
