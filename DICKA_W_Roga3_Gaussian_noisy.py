# %%
import numpy as np
from math import sqrt, log2, log, pi, cos, sin
import ncpol2sdpa as ncp
from sympy.physics.quantum.dagger import Dagger
from ncpol2sdpa.nc_utils import ncdegree, get_monomials
from ncpol2sdpa.solver_common import get_xmat_value
import mosek
import chaospy
import qutip as qtp
# from joblib import Parallel, delayed, parallel_backend
from glob import glob
from scipy.optimize import minimize
# %%

def stateG3(v, eta, pd):
  Gamma1 = np.array([[-1+(8*(1+v))/(3*(8+(-1+v)*eta))+(4*(1+v))/(6+3*(-1+v)*eta), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, 0, 0],\
                     [0, -1+(8*(1+v))/(3*(8+(-1+v)*eta))+(4*(1+v))/(6+3*(-1+v)*eta), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, 0],\
                     [(2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, -1+(8*(1+v))/(3*(8+(-1+v)*eta))+(4*(1+v))/(6+3*(-1+v)*eta), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, 0, 0],\
                     [0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, -1+(8*(1+v))/(3*(8+(-1+v)*eta))+(4*(1+v))/(6+3*(-1+v)*eta), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, 0],\
                     [(2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, -1+(8*(1+v))/(3*(8+(-1+v)*eta))+(4*(1+v))/(6+3*(-1+v)*eta), 0, 0, 0],\
                     [0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, (2*(-1+v**2)*eta)/((2+(-1+v)*eta)*(8+(-1+v)*eta)), 0, -1+(8*(1+v))/(3*(8+(-1+v)*eta))+(4*(1+v))/(6+3*(-1+v)*eta), 0, 0],\
                     [0, 0, 0, 0, 0, 0, 1, 0],\
                     [0, 0, 0, 0, 0, 0, 0, 1]])

  Gamma2 = np.array([[-1+(2*(1+v))/(2+(-1+v)*eta), 0, 0, 0, 0, 0, 0, 0],\
                     [0, -1+(2*(1+v))/(2+(-1+v)*eta), 0, 0, 0, 0, 0, 0],\
                     [0, 0, -1+(2*(1+v))/(2+(-1+v)*eta), 0, 0, 0, 0, 0],\
                     [0, 0, 0, -1+(2*(1+v))/(2+(-1+v)*eta), 0, 0, 0, 0],\
                     [0, 0, 0, 0, -1+(2*(1+v))/(2+(-1+v)*eta), 0, 0, 0],\
                     [0, 0, 0, 0, 0, -1+(2*(1+v))/(2+(-1+v)*eta), 0, 0],\
                     [0, 0, 0, 0, 0, 0, 1, 0],\
                     [0, 0, 0, 0, 0, 0, 0, 1]])

  Gamma1ABC = Gamma1[np.ix_([True, True, True, True, True, True, False, False],[True, True, True, True, True, True, False, False])]
  Gamma1ABD = Gamma1[np.ix_([True, True, True, True, False, False, True, True],[True, True, True, True, False, False, True, True])]
  Gamma1ACD = Gamma1[np.ix_([True, True, False, False, True, True, True, True],[True, True, False, False, True, True, True, True])]
  Gamma1BCD = Gamma1[np.ix_([False, False, True, True, True, True, True, True],[False, False, True, True, True, True, True, True])]
  Gamma1AB  = Gamma1[np.ix_([True, True, True, True, False, False, False, False],[True, True, True, True, False, False, False, False])]
  Gamma1AC  = Gamma1[np.ix_([True, True, False, False, True, True, False, False],[True, True, False, False, True, True, False, False])]
  Gamma1AD  = Gamma1[np.ix_([True, True, False, False, False, False, True, True],[True, True, False, False, False, False, True, True])]
  Gamma1BC  = Gamma1[np.ix_([False, False, True, True, True, True, False, False],[False, False, True, True, True, True, False, False])]
  Gamma1BD  = Gamma1[np.ix_([False, False, True, True, False, False, True, True],[False, False, True, True, False, False, True, True])]
  Gamma1CD  = Gamma1[np.ix_([False, False, False, False, True, True, True, True],[False, False, False, False, True, True, True, True])]
  Gamma1A   = Gamma1[np.ix_([True, True, False, False, False, False, False, False],[True, True, False, False, False, False, False, False])]
  Gamma1B   = Gamma1[np.ix_([False, False, True, True, False, False, False, False],[False, False, True, True, False, False, False, False])]
  Gamma1C   = Gamma1[np.ix_([False, False, False, False, True, True, False, False],[False, False, False, False, True, True, False, False])]
  Gamma1D   = Gamma1[np.ix_([False, False, False, False, False, False, True, True],[False, False, False, False, False, False, True, True])]

  Gamma2ABC = Gamma2[np.ix_([True, True, True, True, True, True, False, False],[True, True, True, True, True, True, False, False])]
  Gamma2ABD = Gamma2[np.ix_([True, True, True, True, False, False, True, True],[True, True, True, True, False, False, True, True])]
  Gamma2ACD = Gamma2[np.ix_([True, True, False, False, True, True, True, True],[True, True, False, False, True, True, True, True])]
  Gamma2BCD = Gamma2[np.ix_([False, False, True, True, True, True, True, True],[False, False, True, True, True, True, True, True])]
  Gamma2AB  = Gamma2[np.ix_([True, True, True, True, False, False, False, False],[True, True, True, True, False, False, False, False])]
  Gamma2AC  = Gamma2[np.ix_([True, True, False, False, True, True, False, False],[True, True, False, False, True, True, False, False])]
  Gamma2AD  = Gamma2[np.ix_([True, True, False, False, False, False, True, True],[True, True, False, False, False, False, True, True])]
  Gamma2BC  = Gamma2[np.ix_([False, False, True, True, True, True, False, False],[False, False, True, True, True, True, False, False])]
  Gamma2BD  = Gamma2[np.ix_([False, False, True, True, False, False, True, True],[False, False, True, True, False, False, True, True])]
  Gamma2CD  = Gamma2[np.ix_([False, False, False, False, True, True, True, True],[False, False, False, False, True, True, True, True])]
  Gamma2A   = Gamma2[np.ix_([True, True, False, False, False, False, False, False],[True, True, False, False, False, False, False, False])]
  Gamma2B   = Gamma2[np.ix_([False, False, True, True, False, False, False, False],[False, False, True, True, False, False, False, False])]
  Gamma2C   = Gamma2[np.ix_([False, False, False, False, True, True, False, False],[False, False, False, False, True, True, False, False])]
  Gamma2D   = Gamma2[np.ix_([False, False, False, False, False, False, True, True],[False, False, False, False, False, False, True, True])]

  return Gamma1, Gamma1ABC, Gamma1ABD, Gamma1ACD, Gamma1BCD, Gamma1AB, Gamma1AC, Gamma1AD, Gamma1BC, Gamma1BD, Gamma1CD, Gamma1A, Gamma1B, Gamma1C, Gamma1D, Gamma2, Gamma2ABC, Gamma2ABD, Gamma2ACD, Gamma2BCD, Gamma2AB, Gamma2AC, Gamma2AD, Gamma2BC, Gamma2BD, Gamma2CD, Gamma2A, Gamma2B, Gamma2C, Gamma2D

def Probdist(v, eta, pd, a, b, c, d):
  Gamma1, Gamma1ABC, Gamma1ABD, Gamma1ACD, Gamma1BCD, Gamma1AB, Gamma1AC, Gamma1AD, Gamma1BC, Gamma1BD, Gamma1CD, Gamma1A, Gamma1B, Gamma1C, Gamma1D, Gamma2, Gamma2ABC, Gamma2ABD, Gamma2ACD, Gamma2BCD, Gamma2AB, Gamma2AC, Gamma2AD, Gamma2BC, Gamma2BD, Gamma2CD, Gamma2A, Gamma2B, Gamma2C, Gamma2D = stateG3(v, eta, pd)
  I2 = np.array([[1, 0], [0, 1]])
  I4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
  I6 = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]])
  I8 = np.array([[1, 0, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 0, 0, 1]])
  O2 = np.array([[0, 1], [-1, 0]])
  O4 = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]])
  O6 = np.array([[0, 1, 0, 0, 0, 0], [-1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0], [0, 0, -1, 0, 0, 0], [0, 0, 0, 0, 0, 1], [0, 0, 0, 0, -1, 0]])
  O8 = np.array([[0, 1, 0, 0, 0, 0, 0, 0], [-1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0], [0, 0, -1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0], [0, 0, 0, 0, -1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 0, -1, 0]])

  d = np.array([[2*a, 0, 2*b, 0, 2*c, 0, 2*d, 0]])
  dABCD = d.T
  dABC = d[np.ix_([True], [True, True, True, True, True, True, False, False])].T
  dABD = d[np.ix_([True], [True, True, True, True, False, False, True, True])].T
  dACD = d[np.ix_([True], [True, True, False, False, True, True, True, True])].T
  dBCD = d[np.ix_([True], [False, False, True, True, True, True, True, True])].T
  dAB  = d[np.ix_([True], [True, True, True, True, False, False, False, False])].T
  dAC  = d[np.ix_([True], [True, True, False, False, True, True, False, False])].T
  dAD  = d[np.ix_([True], [True, True, False, False, False, False, True, True])].T
  dBC  = d[np.ix_([True], [False, False, True, True, True, True, False, False])].T
  dBD  = d[np.ix_([True], [False, False, True, True, False, False, True, True])].T
  dCD  = d[np.ix_([True], [False, False, False, False, True, True, True, True])].T
  dA   = d[np.ix_([True], [True, True, False, False, False, False, False, False])].T
  dB   = d[np.ix_([True], [False, False, True, True, False, False, False, False])].T
  dC   = d[np.ix_([True], [False, False, False, False, True, True, False, False])].T
  dD   = d[np.ix_([True], [False, False, False, False, False, False, True, True])].T

  P1 = -((32*(-1+pd)**3)/((2+(-1+v)*eta)**2*(8+(-1+v)*eta)))
  P2 = (8*(-1+pd)**4)/(2+(-1+v)*eta)**3
  P = P1-P2

  P0ABCD = 1/P*(16*P1/sqrt(np.linalg.det(O8@(Gamma1+I8)@(O8.T)))*np.exp(-0.5*((O8@dABCD).T)@np.linalg.inv(O8@(Gamma1+I8)@((O8).T))@(O8@dABCD))-16*P2/sqrt(np.linalg.det(O8@(Gamma2+I8)@(O8.T)))*np.exp(-0.5*((O8@dABCD).T)@np.linalg.inv(O8@(Gamma2+I8)@((O8).T))@(O8@dABCD)))
  P0ABC  = 1/P*(8*P1/sqrt(np.linalg.det(O6@(Gamma1ABC+I6)@(O6.T)))*np.exp(-0.5*((O6@dABC).T)@np.linalg.inv(O6@(Gamma1ABC+I6)@((O6).T))@(O6@dABC))-8*P2/sqrt(np.linalg.det(O6@(Gamma2ABC+I6)@(O6.T)))*np.exp(-0.5*((O6@dABC).T)@np.linalg.inv(O6@(Gamma2ABC+I6)@((O6).T))@(O6@dABC)))
  P0ABD  = 1/P*(8*P1/sqrt(np.linalg.det(O6@(Gamma1ABD+I6)@(O6.T)))*np.exp(-0.5*((O6@dABD).T)@np.linalg.inv(O6@(Gamma1ABD+I6)@((O6).T))@(O6@dABD))-8*P2/sqrt(np.linalg.det(O6@(Gamma2ABD+I6)@(O6.T)))*np.exp(-0.5*((O6@dABD).T)@np.linalg.inv(O6@(Gamma2ABD+I6)@((O6).T))@(O6@dABD)))
  P0ACD  = 1/P*(8*P1/sqrt(np.linalg.det(O6@(Gamma1ACD+I6)@(O6.T)))*np.exp(-0.5*((O6@dACD).T)@np.linalg.inv(O6@(Gamma1ACD+I6)@((O6).T))@(O6@dACD))-8*P2/sqrt(np.linalg.det(O6@(Gamma2ACD+I6)@(O6.T)))*np.exp(-0.5*((O6@dACD).T)@np.linalg.inv(O6@(Gamma2ACD+I6)@((O6).T))@(O6@dACD)))
  P0BCD  = 1/P*(8*P1/sqrt(np.linalg.det(O6@(Gamma1BCD+I6)@(O6.T)))*np.exp(-0.5*((O6@dBCD).T)@np.linalg.inv(O6@(Gamma1BCD+I6)@((O6).T))@(O6@dBCD))-8*P2/sqrt(np.linalg.det(O6@(Gamma2BCD+I6)@(O6.T)))*np.exp(-0.5*((O6@dBCD).T)@np.linalg.inv(O6@(Gamma2BCD+I6)@((O6).T))@(O6@dBCD)))
  P0AB   = 1/P*(4*P1/sqrt(np.linalg.det(O4@(Gamma1AB+I4)@(O4.T)))*np.exp(-0.5*((O4@dAB).T)@np.linalg.inv(O4@(Gamma1AB+I4)@((O4).T))@(O4@dAB))-4*P2/sqrt(np.linalg.det(O4@(Gamma2AB+I4)@(O4.T)))*np.exp(-0.5*((O4@dAB).T)@np.linalg.inv(O4@(Gamma2AB+I4)@((O4).T))@(O4@dAB)))
  P0AC   = 1/P*(4*P1/sqrt(np.linalg.det(O4@(Gamma1AC+I4)@(O4.T)))*np.exp(-0.5*((O4@dAC).T)@np.linalg.inv(O4@(Gamma1AC+I4)@((O4).T))@(O4@dAC))-4*P2/sqrt(np.linalg.det(O4@(Gamma2AC+I4)@(O4.T)))*np.exp(-0.5*((O4@dAC).T)@np.linalg.inv(O4@(Gamma2AC+I4)@((O4).T))@(O4@dAC)))
  P0AD   = 1/P*(4*P1/sqrt(np.linalg.det(O4@(Gamma1AD+I4)@(O4.T)))*np.exp(-0.5*((O4@dAD).T)@np.linalg.inv(O4@(Gamma1AD+I4)@((O4).T))@(O4@dAD))-4*P2/sqrt(np.linalg.det(O4@(Gamma2AD+I4)@(O4.T)))*np.exp(-0.5*((O4@dAD).T)@np.linalg.inv(O4@(Gamma2AD+I4)@((O4).T))@(O4@dAD)))
  P0BC   = 1/P*(4*P1/sqrt(np.linalg.det(O4@(Gamma1BC+I4)@(O4.T)))*np.exp(-0.5*((O4@dBC).T)@np.linalg.inv(O4@(Gamma1BC+I4)@((O4).T))@(O4@dBC))-4*P2/sqrt(np.linalg.det(O4@(Gamma2BC+I4)@(O4.T)))*np.exp(-0.5*((O4@dBC).T)@np.linalg.inv(O4@(Gamma2BC+I4)@((O4).T))@(O4@dBC)))
  P0BD   = 1/P*(4*P1/sqrt(np.linalg.det(O4@(Gamma1BD+I4)@(O4.T)))*np.exp(-0.5*((O4@dBD).T)@np.linalg.inv(O4@(Gamma1BD+I4)@((O4).T))@(O4@dBD))-4*P2/sqrt(np.linalg.det(O4@(Gamma2BD+I4)@(O4.T)))*np.exp(-0.5*((O4@dBD).T)@np.linalg.inv(O4@(Gamma2BD+I4)@((O4).T))@(O4@dBD)))
  P0CD   = 1/P*(4*P1/sqrt(np.linalg.det(O4@(Gamma1CD+I4)@(O4.T)))*np.exp(-0.5*((O4@dCD).T)@np.linalg.inv(O4@(Gamma1CD+I4)@((O4).T))@(O4@dCD))-4*P2/sqrt(np.linalg.det(O4@(Gamma2CD+I4)@(O4.T)))*np.exp(-0.5*((O4@dCD).T)@np.linalg.inv(O4@(Gamma2CD+I4)@((O4).T))@(O4@dCD)))
  P0A    = 1/P*(2*P1/sqrt(np.linalg.det(O2@(Gamma1A+I2)@(O2.T)))*np.exp(-0.5*((O2@dA).T)@np.linalg.inv(O2@(Gamma1A+I2)@((O2).T))@(O2@dA))-2*P2/sqrt(np.linalg.det(O2@(Gamma2A+I2)@(O2.T)))*np.exp(-0.5*((O2@dA).T)@np.linalg.inv(O2@(Gamma2A+I2)@((O2).T))@(O2@dA)))
  P0B    = 1/P*(2*P1/sqrt(np.linalg.det(O2@(Gamma1B+I2)@(O2.T)))*np.exp(-0.5*((O2@dB).T)@np.linalg.inv(O2@(Gamma1B+I2)@((O2).T))@(O2@dB))-2*P2/sqrt(np.linalg.det(O2@(Gamma2B+I2)@(O2.T)))*np.exp(-0.5*((O2@dB).T)@np.linalg.inv(O2@(Gamma2B+I2)@((O2).T))@(O2@dB)))
  P0C    = 1/P*(2*P1/sqrt(np.linalg.det(O2@(Gamma1C+I2)@(O2.T)))*np.exp(-0.5*((O2@dC).T)@np.linalg.inv(O2@(Gamma1C+I2)@((O2).T))@(O2@dC))-2*P2/sqrt(np.linalg.det(O2@(Gamma2C+I2)@(O2.T)))*np.exp(-0.5*((O2@dC).T)@np.linalg.inv(O2@(Gamma2C+I2)@((O2).T))@(O2@dC)))
  P0D    = 1/P*(2*P1/sqrt(np.linalg.det(O2@(Gamma1D+I2)@(O2.T)))*np.exp(-0.5*((O2@dD).T)@np.linalg.inv(O2@(Gamma1D+I2)@((O2).T))@(O2@dD))-2*P2/sqrt(np.linalg.det(O2@(Gamma2D+I2)@(O2.T)))*np.exp(-0.5*((O2@dD).T)@np.linalg.inv(O2@(Gamma2D+I2)@((O2).T))@(O2@dD)))


  return P0ABC[0][0], P0AB[0][0], P0AC[0][0], P0BC[0][0], P0A[0][0], P0B[0][0], P0C[0][0], P



def cond_ent(joint, marg):
    hab, hb = 0.0, 0.0

    for prob in joint:
        if 0.0 < prob < 1.0:
            hab += -prob*log2(prob)

    for prob in marg:
        if 0.0 < prob < 1.0:
            hb += -prob*log2(prob)

    return hab - hb

def HAgB(sys, v, eta, pd, pn):
    [a0, a1, b0, b1, c0, c1] = sys[:]

    p0A = Probdist(v, eta, pd, a0, a0, 0, 0)[4]
    p0B = Probdist(v, eta, pd, a0, a0, 0, 0)[5]
    p1B = 1 - p0B
    p00 = Probdist(v, eta, pd, a0, a0, 0, 0)[1]
    p01 = p0A - p00
    p10 = p0B - p00
    p11 = 1 - p00 - p01 - p10

    pp00 = (1-pn) * p00 + pn * p10
    pp01 = (1-pn) * p01 + pn * p11
    pp10 = (1-pn) * p10 + pn * p00
    pp11 = (1-pn) * p11 + pn * p01

    qjoint = [pp00, pp01, pp10, pp11]
    qmarg = [p0B, p1B]

    return cond_ent(qjoint, qmarg)

def NormalizationCheck(sys, v, eta, pd, pn):
    [a0, a1, b0, b1, c0, c1] = sys[:]

    pA = Probdist(v, eta, pd, a0, b0, c0, 0)[4]
    pB = Probdist(v, eta, pd, a0, b0, c0, 0)[5]
    pC = Probdist(v, eta, pd, a0, b0, c0, 0)[6]
    pAB = Probdist(v, eta, pd, a0, b0, c0, 0)[1]
    pAC = Probdist(v, eta, pd, a0, b0, c0, 0)[2]
    pBC = Probdist(v, eta, pd, a0, b0, c0, 0)[3]
    pABC = Probdist(v, eta, pd, a0, b0, c0, 0)[0]

    p000 = pABC
    p001 = pAB - pABC
    p010 = pAC - pABC
    p100 = pBC - pABC
    p011 = pA - pAB - pAC + pABC
    p101 = pB - pAB - pBC + pABC
    p110 = pC - pAC - pBC + pABC
    p111 = 1 - pA - pB - pC + pAB + pAC + pBC - pABC

    return p000, p001, p010, p100, p011, p101, p110, p111, p000+p001+p010+p100+p011+p101+p110+p111

# %%
# Normalization Check in APPENDIX E

# NormalizationCheck([0.02120924011860573, -0.4123908661803888, 0.1688709280187354, -0.297814184912848, 0.16917174278179228, -0.29814909838596165], 1.02, 1, 1e-6, 0.005)
# print(0.0404388654391096+0.2935263947708047+0.2935293985775445+0.3087909810679566+0.0374095370397070+0.0128596188971698+0.0128229692821976+0.0006222349255104)

# %%

def objective(ti, pn):
    obj = 0.0
    F = [A[0][0], 1 - A[0][0]]
    for a in range(A_config[0]):
        b = (a + 1) % 2
        M = (1-pn) * F[a] + pn * F[b]
        obj += M * (Z[a] + Dagger(Z[a]) + (1-ti)*Dagger(Z[a])*Z[a]) + ti*Z[a]*Dagger(Z[a])

    return obj

def score_constraints(sys, v, eta, pd):
    [a0, a1, b0, b1, c0, c1] = sys[:]

    a_list = [a0, a1]
    b_list = [b0, b1]
    c_list = [c0, c1]

    constraints = []
    for x in range(2):
        for y in range(2):
            for z in range(2):
                constraints += [A[x][0]*B[y][0]*C[z][0] - Probdist(v, eta, pd, a_list[x], b_list[y], c_list[z], 0)[0]]

    for x in range(2):
        for y in range(2):
            constraints += [A[x][0]*B[y][0] - Probdist(v, eta, pd, a_list[x], b_list[y], 0, 0)[1]]
    for x in range(2):
        for z in range(2):
            constraints += [A[x][0]*C[z][0] - Probdist(v, eta, pd, a_list[x], 0, c_list[z], 0)[2]]
    for y in range(2):
        for z in range(2):
            constraints += [B[y][0]*C[z][0] - Probdist(v, eta, pd, 0, b_list[y], c_list[z], 0)[3]]

    constraints += [A[0][0] - Probdist(v, eta, pd, a_list[0], 0, 0, 0)[4]]
    constraints += [B[0][0] - Probdist(v, eta, pd, 0, b_list[0], 0, 0)[5]]
    constraints += [A[1][0] - Probdist(v, eta, pd, a_list[1], 0, 0, 0)[4]]
    constraints += [B[1][0] - Probdist(v, eta, pd, 0, b_list[1], 0, 0)[5]]
    constraints += [C[0][0] - Probdist(v, eta, pd, 0, 0, c_list[0], 0)[6]]
    constraints += [C[1][0] - Probdist(v, eta, pd, 0, 0, c_list[1], 0)[6]]

    return constraints[:]

def sys2vec(sys, v, eta, pd):
    [a0, a1, b0, b1, c0, c1] = sys[:]

    a_list = [a0, a1]
    b_list = [b0, b1]
    c_list = [c0, c1]

    vec = []
    for x in range(2):
        for y in range(2):
            for z in range(2):
                vec += [Probdist(v, eta, pd, a_list[x], b_list[y], c_list[z], 0)[0]]

    for x in range(2):
        for y in range(2):
            vec += [Probdist(v, eta, pd, a_list[x], b_list[y], 0, 0)[1]]
    for x in range(2):
        for z in range(2):
            vec += [Probdist(v, eta, pd, a_list[x], 0, c_list[z], 0)[2]]
    for y in range(2):
        for z in range(2):
            vec += [Probdist(v, eta, pd, 0, b_list[y], c_list[z], 0)[3]]

    vec += [Probdist(v, eta, pd, a_list[0], 0, 0, 0)[4]]
    vec += [Probdist(v, eta, pd, 0, b_list[0], 0, 0)[5]]
    vec += [Probdist(v, eta, pd, a_list[1], 0, 0, 0)[4]]
    vec += [Probdist(v, eta, pd, 0, b_list[1], 0, 0)[5]]
    vec += [Probdist(v, eta, pd, 0, 0, c_list[0], 0)[6]]
    vec += [Probdist(v, eta, pd, 0, 0, c_list[1], 0)[6]]

    return vec

def compute_entropy(SDP, pn):
    ck = 0.0    
    ent = 0.0      

    if KEEP_M:
        num_opt = len(T)
    else:
        num_opt = len(T) - 1
        ent = 2 * pn * (1-pn) * W[-1] / log(2)

    for k in range(num_opt):
        ck = W[k]/(T[k] * log(2))
        new_objective = objective(T[k], pn)

        SDP.set_objective(new_objective)
        SDP.solve('mosek', solverparameters = {'num_threads': int(NUM_SUBWORKERS)})

        # SDP with tighter solver tolerances
        # SDP.solve("mosek", solverparameters={
        # "num_threads": int(NUM_SUBWORKERS),
        # "dparam.intpnt_co_tol_pfeas": 1e-9,
        # "dparam.intpnt_co_tol_dfeas": 1e-9,
        # "dparam.intpnt_co_tol_rel_gap": 1e-9})

        if SDP.status == 'optimal':
            ent += ck * (1 + SDP.dual)
        else:
            ent = 0
            if VERBOSE:
                print('Bad solve: ', k, SDP.status)
            break

    return ent

def sdp_dual_vec(SDP):
    raw_vec = SDP.y_mat[-52:]
    vec = [raw_vec[2*k][0][0] - raw_vec[2*k + 1][0][0] for k in range(26)]
    return np.array(vec[:])

def compute_rate(SDP, sys, v, eta, pd, pn):
    score_cons = score_constraints(sys[:], v, eta, pd)
    SDP.process_constraints(equalities = op_eqs,
                        inequalities = op_ineqs,
                        momentequalities = moment_eqs[:] + score_cons[:],
                        momentinequalities = moment_ineqs)
    ent = compute_entropy(SDP, pn)
    err = HAgB(sys, v, eta, pd, pn)
    return ent - err

def compute_dual_vector(SDP, pn):
    dual_vec = np.zeros(26)
    ck = 0.0
    ent = 0.0

    if KEEP_M:
        num_opt = len(T)
    else:
        num_opt = len(T) - 1
        ent = 2 * pn * (1-pn) * W[-1] / log(2)

    for k in range(num_opt):
        ck = W[k]/(T[k] * log(2))
        new_objective = objective(T[k], pn)

        SDP.set_objective(new_objective)
        SDP.solve('mosek',solverparameters = {'num_threads': int(NUM_SUBWORKERS)})

        if SDP.status == 'optimal':
            ent += ck * (1 + SDP.dual)
            d = sdp_dual_vec(SDP)
            dual_vec = dual_vec + ck * d
        else:
            ent = 0
            dual_vec = np.zeros(26)
            break

    return dual_vec, ent

def optimise_sys(SDP, sys, v, eta, pd, pn):
    NEEDS_IMPROVING = True      
    FIRST_PASS = True              
    improved_sys = sys[:]       
    best_sys = sys[:]              
    dual_vec = np.zeros(26)  

    while(NEEDS_IMPROVING):
        if not FIRST_PASS:
            def f0(x):
                p = sys2vec(x, v, eta, pd)
                return -np.dot(p, dual_vec) + HAgB(x, v, eta, pd, pn)

            bounds = [[-5, 5]] + [[-5,5] for _ in range(len(sys) - 1)]
            res = minimize(f0, improved_sys[:], bounds = bounds)
            improved_sys = res.x.tolist()[:] 

        score_cons = score_constraints(improved_sys[:], v, eta, pd)
        SDP.process_constraints(equalities = op_eqs,
                            inequalities = op_ineqs,
                            momentequalities = moment_eqs[:] + score_cons[:],
                            momentinequalities = moment_ineqs)

        dual_vec, new_ent = compute_dual_vector(SDP, pn)
        new_rate = new_ent - HAgB(improved_sys[:], v, eta, pd, pn)

        if not FIRST_PASS:
            if new_rate < best_rate + best_rate*EPS_M or new_rate < best_rate + EPS_A :
                NEEDS_IMPROVING = False
        else:
            starting_rate = new_rate
            best_rate = new_rate
            FIRST_PASS = False

        if new_rate > best_rate:
            print('Optimizing sys (eta, pn) =', (eta, pn), ' ... ', starting_rate, '->', new_rate)
            best_rate = new_rate
            best_sys = improved_sys[:]


    return best_rate, best_sys[:]

def optimise_pn(SDP, sys, v, eta, pd, pn):
    pn_eps = 0.01    # Can be tuned
    pn_eps_min = 0.005

    opt_pn = pn
    rate = compute_rate(SDP, sys, v, eta, pd, pn)
    starting_rate = rate

    if pn - pn_eps < 0:
        LEFT = 0
    else:
        new_rate = compute_rate(SDP, sys, v, eta, pd, opt_pn - pn_eps)
        if new_rate > rate:
            opt_pn = opt_pn - pn_eps
            rate = new_rate
            print('Optimizing pn (eta, pn) =', (eta, opt_pn), ' ... ', starting_rate, '->', rate)
            LEFT = 1
        else:
            LEFT = 0


    def next_pn(pn0, step_size):
        pn1 = pn0 + ((-1)**LEFT) * step_size
        if pn1 >= 0 and pn1 <= 0.5:
            return pn1
        elif step_size/2 >= pn_eps_min:
            return next_pn(pn0, step_size/2)
        else:
            return -1


    STILL_OPTIMIZING = 1

    while STILL_OPTIMIZING:
        new_pn = next_pn(opt_pn, pn_eps)
        if new_pn < 0:
            break

        new_rate = compute_rate(SDP, sys, v, eta, pd, new_pn)

        if new_rate > rate:
            opt_pn = new_pn
            rate = new_rate
            print('Optimizing pn (eta, pn) =', (eta, opt_pn), ' ... ', starting_rate, '->', rate)
        else:
            pn_eps = pn_eps / 2
            if pn_eps < pn_eps_min:
                STILL_OPTIMIZING = 0

    return rate, opt_pn

def optimise_rate(SDP, sys, v, eta, pd, pn):
    STILL_OPTIMIZING = 1

    best_rate = compute_rate(SDP, sys, v, eta, pd, pn)
    best_sys = sys[:]
    best_pn = pn

    while STILL_OPTIMIZING:
        _, new_sys = optimise_sys(SDP, best_sys[:], v, eta, pd, best_pn)
        new_rate, new_pn = optimise_pn(SDP, new_sys[:], v, eta, pd, best_pn)


        if (new_rate < best_rate + best_rate*EPS_M) or (new_rate < best_rate + EPS_A):
            STILL_OPTIMIZING = 0

        if new_rate > best_rate:
            best_rate = new_rate
            best_sys = new_sys[:]
            best_pn = new_pn

    return best_rate, best_sys, best_pn

def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C))

    for a in ncp.flatten([A,B,C]):
        for z in Z:
            subs.update({z*a : a*z, Dagger(z)*a : a*Dagger(z)})

    return subs


def get_extra_monomials_fast():
    monos = []
    Aflat = ncp.flatten(A)
    Bflat = ncp.flatten(B)
    Cflat = ncp.flatten(C)
    
    ABC = [z for z in get_monomials(Aflat+Bflat+Cflat,3) if ncdegree(z)>=3]

    return monos[:] + ABC[:]

def generate_quadrature(m):
    t, w = chaospy.quadrature.radau(m, chaospy.Uniform(0, 1), 1)
    t = t[0]
    return t, w


# %%

LEVEL = 2                       # NPA relaxation level
M = 4                            # Number of nodes / 2 in gaussian quadrature
T, W = generate_quadrature(M)    # Nodes, weights of quadrature
KEEP_M = 0                        # Optimizing mth objective function?
VERBOSE = 1                        # If > 1 then ncpol2sdpa will also be verbose
EPS_M, EPS_A = 1e-4, 1e-4        # Multiplicative/Additive epsilon in iterative optimization
NUM_SUBWORKERS = 4                # Number of subworkers to parallelize sdp to

A_config = [2,2]
B_config = [2,2]
C_config = [2,2]

A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
Z = ncp.generate_operators('Z', 2, hermitian=0)

substitutions = get_subs()        
moment_ineqs = []                  
moment_eqs = []                
op_eqs = []                     
op_ineqs = []                      
extra_monos = get_extra_monomials_fast()

#Parameters
v = 1.02 # mean photon number
eta = 0.596 # loss
pd = 10**(-6) # dark count probability
test_pn = 0.02 # noisy preprocessing probability


test_sys = [0.02785445807083174, -0.4684669944961519, 0.19063788531852496, -0.33929644588862296, 0.19061896343350884, -0.33929425661103346]
score_cons = score_constraints(test_sys[:], v, eta, pd)
ops = ncp.flatten([A,B,C,Z]) 
obj = objective(1, test_pn)  

sdp = ncp.SdpRelaxation(ops, verbose = VERBOSE-1, normalized=True, parallel=0)
sdp.get_relaxation(level = LEVEL,
                    equalities = op_eqs[:],
                    inequalities = op_ineqs[:],
                    momentequalities = moment_eqs[:] + score_cons[:],
                    momentinequalities = moment_ineqs[:],
                    objective = obj,
                    substitutions = substitutions,
                    extramonomials = extra_monos)

ent = compute_entropy(sdp, test_pn)
err = HAgB(test_sys, v, eta, pd, test_pn)
g = ent - err
print(ent)
print(err)
print(g)

# opt_rate, opt_sys, opt_pn = optimise_rate(sdp, test_sys[:], v, eta, pd, test_pn)
# print(opt_rate)
# print(opt_sys)
# print(opt_pn)
# print(HAgB(opt_sys, v, eta, pd, opt_pn))

# %%

# test_sys = [0.02112699512048169, -0.4109419736707373, 0.16855576867670777, -0.2963292492543805, 0.1689861286776651, -0.29679782185984954]
# etas = np.arange(1,0,-0.0005)
# entropy = []
# successprob = []
# for eta in etas:
#     sdp.process_constraints(equalities = op_eqs[:],
# 						inequalities = op_ineqs[:],
# 						momentequalities = moment_eqs[:]+ score_constraints(test_sys, v, eta, pd),
# 						momentinequalities = moment_ineqs[:] )
#     opt_rate, opt_sys, opt_pn = optimise_rate(sdp, test_sys[:], v, eta, pd, test_pn)
#     entropy += [opt_rate]
#     successprob += [Probdist(v, eta, pd, 0, 0, 0, 0)[7]]
#     print(eta, opt_rate)
#     print(eta, opt_sys)
#     print(eta, test_pn)
#     test_sys = opt_sys
#     test_pn = opt_pn
#     if opt_rate < 0:
#         break


# print(entropy)
# print(successprob)
# np.savetxt('rogaW3gaussiannoisyent.csv', np.array([entropy]).T, delimiter = ',')
# np.savetxt('rogaW3gaussiannoisyprob.csv', np.array([successprob]).T, delimiter = ',')