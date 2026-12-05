Vendored subset of cminpack (https://github.com/devernay/cminpack), release v1.3.16 (commit 07eea43dd3c6ea7a7bb38433cd06a7a75fda2c07):
hybrd and lmdif with their helpers -- the MINPACK routines behind scipy.optimize.root(method='hybr'/'lm').
License: CopyrightMINPACK.txt.
Local change: enorm.c uses the original MINPACK rdwarf/rgiant constants (as scipy's Fortran MINPACK).
