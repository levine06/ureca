"""The development proteins the guidance fraction is selected on, and the fractions tried.

Kept in one module so the staging job, the selection job and the analysis cannot drift apart. Fixed before the
selection runs; changing either list after seeing results would make the selection meaningless.

Eight development proteins spanning 96-291 residues. Development was used to fit the v2 forward model and is never
part of the A-E deliverable, so selecting a step size here cannot contaminate the validation or test tables.
"""
DEV_PROTEINS = ["1WHP_A", "2YWZ_A", "2ID7_A", "1L66_A", "1KN3_A", "1XVO_A", "3V68_A", "2ANP_A"]
SEEDS = [42, 7]
SAMPLES = 2
FRACTIONS = [0.5, 1.0, 1.5, 2.0]
