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
from glob import glob
from scipy.optimize import minimize, linprog
import random
import itertools

# %%

def DualVectorFull322(rho, t0, t1, t2, t3, t4, t5, eta):

  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C))

    for a in ncp.flatten([A,B,C]):
        for z in Z[0]:
            subs.update({z*a : a*z, Dagger(z)*a : a*Dagger(z)})

    return subs

  def score_constraints(Rho, sys, eta):
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, b0, b1, c0, c1] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10

    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]

    A_list = [[A[0][0], 1-A[0][0]], [A[1][0], 1-A[1][0]]]
    B_list = [[B[0][0], 1-B[0][0]], [B[1][0], 1-B[1][0]]]
    C_list = [[C[0][0], 1-C[0][0]], [C[1][0], 1-C[1][0]]]


    constraints = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for x in range(2):
                    for y in range(2):
                        for z in range(2):
                            constraints += [A_list[a][x]*B_list[b][y]*C_list[c][z] - (rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z])).tr().real]


    return constraints[:]

  def sys2vec(Rho, sys, eta):
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, b0, b1, c0, c1] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10

    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]

    vec = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for x in range(2):
                    for y in range(2):
                        for z in range(2):
                            vec += [(rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z])).tr().real]

    return vec

  def sdp_dual_vec(SDP):
    raw_vec = SDP.y_mat[-128:]
    vec = [raw_vec[2*k][0][0] - raw_vec[2*k + 1][0][0] for k in range(64)]
    return np.array(vec[:])

  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  Z_config = [3]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  Z = [Zz for Zz in ncp.generate_measurements(Z_config, 'Z')]

  substitutions = get_subs()  
  moment_ineqs = []       
  moment_eqs = []          
  op_eqs = []             
  op_ineqs = []                     
  extra_monos = [] 

  op_ineqs += [1-Z[0][0]-Z[0][1]]
  op_ineqs += [Z[0][0]]
  op_ineqs += [Z[0][1]]

  sys = [pi/4, t0, t1, t2, t3, t4, t5]

  level = 3
  score_cons = []
  score_cons += score_constraints(rho, sys, eta)

  ops = ncp.flatten([A,B,C,Z]) 
  obj = A[0][0]*Z[0][0]+A[0][1]*Z[0][1]     

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs,inequalities = op_ineqs, momentequalities = moment_eqs[:]+score_cons[:],momentinequalities = moment_ineqs, extramonomials = extra_monos)
  sdp.solve('mosek')
  Dualvec = sdp_dual_vec(sdp)

  sysvec = sys2vec(rho, sys, eta)
  Maxvio = np.dot(Dualvec, sysvec)
  np.set_printoptions(suppress=True)

  return sdp.dual, Dualvec, Maxvio, sdp.primal

def BellIneqfromDualVecFull322(ineq):
  dualvec = ineq
  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]

  A00 = A[0][0]
  A01 = 1-A[0][0]
  A10 = A[1][0]
  A11 = 1-A[1][0]
  B00 = B[0][0]
  B01 = 1-B[0][0]
  B10 = B[1][0]
  B11 = 1-B[1][0]
  C00 = C[0][0]
  C01 = 1-C[0][0]
  C10 = C[1][0]
  C11 = 1-C[1][0]

  A_list = [[A00, A01], [A10, A11]]
  B_list = [[B00, B01], [B10, B11]]
  C_list = [[C00, C01], [C10, C11]]

  opevec = []
  for a in range(2):
      for b in range(2):
          for c in range(2):
              for x in range(2):
                  for y in range(2):
                      for z in range(2):
                          opevec.append(A_list[a][x]*B_list[b][y]*C_list[c][z])
                          
  Ineq = np.dot(dualvec, opevec)

  return Ineq

def QuantumLimitBellFull322(ineq):
  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C))

    return subs

  Ineq = ineq
  
  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]

  substitutions = get_subs() 
  moment_ineqs = []              
  moment_eqs = []    
  op_eqs = []      
  op_ineqs = []       

  level = 3
  substitutions = ncp.projective_measurement_constraints(A,B,C)

  ops = ncp.flatten([A,B,C])   

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -Ineq, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:],momentinequalities = moment_ineqs)
  sdp.solve('mosek')

  return sdp.dual

def HAgE322(ineq, violation):
  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C))

    return subs
  
  Ineq = ineq
  Vio = violation

  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]

  substitutions = get_subs()        
  moment_ineqs = []                
  moment_eqs = []                   
  op_eqs = []                      
  op_ineqs = []                      

  level = 3
  substitutions = ncp.projective_measurement_constraints(A,B,C)

  ops = ncp.flatten([A,B,C])      
  obj = A[0][0]-A[0][1]
  score_con = [Ineq-Vio]

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:]+score_con[:],momentinequalities = moment_ineqs)
  sdp.solve("mosek")
  # print("Ncpol2sdpa:", sdp.status, sdp.primal, sdp.dual)
  # sdp.write_to_file("tableIII_322.dat-s")
  # np.savez(
  #   "tableIII_322_dual.npz",
  #   constant_term=float(sdp.constant_term),
  #   **{f"block_{i}": np.asarray(block)
  #      for i, block in enumerate(sdp.y_mat)},
  # )

  return sdp.dual, sdp.primal

# %%


def DualVectorFull332(rho, t0, t1, t2, t3, t4, t5, t6, t7, t8, eta):

  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C))

    for a in ncp.flatten([A,B,C]):
        for z in Z[0]:
            subs.update({z*a : a*z, Dagger(z)*a : a*Dagger(z)})

    return subs

  def get_extra_monomials():
    monos = []

    Aflat = ncp.flatten(A)
    Bflat = ncp.flatten(B)
    Cflat = ncp.flatten(C)
    for a in Aflat:
        for b in Bflat:
            for c in Cflat:
                    monos += [a*b*c]

    return monos[:]

  def score_constraints(Rho, sys, eta):
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, a2, b0, b1, b2, c0, c1, c2] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    a20 = 0.5*(1-(1-eta))*(id+cos(a2)*sz+sin(a2)*sx)
    a21 = id - a20
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    b20 = 0.5*(1-(1-eta))*(id+cos(b2)*sz+sin(b2)*sx)
    b21 = id - b20
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10
    c20 = 0.5*(1-(1-eta))*(id+cos(c2)*sz+sin(c2)*sx)
    c21 = id - c20

    A_meas = [[a00, a01], [a10, a11], [a20, a21]]
    B_meas = [[b00, b01], [b10, b11], [b20, b21]]
    C_meas = [[c00, c01], [c10, c11], [c20, c21]]

    A_list = [[A[0][0], 1-A[0][0]], [A[1][0], 1-A[1][0]], [A[2][0], 1-A[2][0]]]
    B_list = [[B[0][0], 1-B[0][0]], [B[1][0], 1-B[1][0]], [B[2][0], 1-B[2][0]]]
    C_list = [[C[0][0], 1-C[0][0]], [C[1][0], 1-C[1][0]], [C[2][0], 1-C[2][0]]]


    constraints = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                for x in range(2):
                    for y in range(2):
                        for z in range(2):
                            constraints += [A_list[a][x]*B_list[b][y]*C_list[c][z] - (rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z])).tr().real]




    return constraints[:]

  def sys2vec(Rho, sys, eta):
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, a2, b0, b1, b2, c0, c1, c2] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    a20 = 0.5*(1-(1-eta))*(id+cos(a2)*sz+sin(a2)*sx)
    a21 = id - a20
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    b20 = 0.5*(1-(1-eta))*(id+cos(b2)*sz+sin(b2)*sx)
    b21 = id - b20
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10
    c20 = 0.5*(1-(1-eta))*(id+cos(c2)*sz+sin(c2)*sx)
    c21 = id - c20

    A_meas = [[a00, a01], [a10, a11], [a20, a21]]
    B_meas = [[b00, b01], [b10, b11], [b20, b21]]
    C_meas = [[c00, c01], [c10, c11], [c20, c21]]

    vec = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                for x in range(2):
                    for y in range(2):
                        for z in range(2):
                            vec += [(rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z])).tr().real]

    return vec

  def sdp_dual_vec(SDP):
    raw_vec = SDP.y_mat[-432:]
    vec = [raw_vec[2*k][0][0] - raw_vec[2*k + 1][0][0] for k in range(216)]
    return np.array(vec[:])

  A_config = [3,2,2]
  B_config = [2,2,2]
  C_config = [2,2,2]
  Z_config = [3]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  Z = [Zz for Zz in ncp.generate_measurements(Z_config, 'Z')]


  substitutions = get_subs()       
  moment_ineqs = []                 
  moment_eqs = []                    
  op_eqs = []                     
  op_ineqs = []                     
  extra_monos = get_extra_monomials() 

  op_ineqs += [1-Z[0][0]-Z[0][1]]
  op_ineqs += [Z[0][0]]
  op_ineqs += [Z[0][1]]

  sys = [pi/4, t0, t1, t2, t3, t4, t5, t6, t7, t8]

  level = 3
  score_cons = []
  score_cons += score_constraints(rho, sys, eta)

  ops = ncp.flatten([A,B,C,Z])      
  obj = A[0][0]*Z[0][0]+A[0][1]*Z[0][1]               

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs,inequalities = op_ineqs, momentequalities = moment_eqs[:]+score_cons[:],momentinequalities = moment_ineqs, extramonomials = extra_monos)
  sdp.solve('mosek')
  Dualvec = sdp_dual_vec(sdp)

  sysvec = sys2vec(rho, sys, eta)
  Maxvio = np.dot(Dualvec, sysvec)
  np.set_printoptions(suppress=True)

  return sdp.dual, Dualvec, Maxvio

def BellIneqfromDualVecFull332(ineq):
  dualvec = ineq
  A_config = [3,2,2]
  B_config = [2,2,2]
  C_config = [2,2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]

  A00 = A[0][0]
  A01 = 1-A[0][0]
  A10 = A[1][0]
  A11 = 1-A[1][0]
  A20 = A[2][0]
  A21 = 1-A[2][0]
  B00 = B[0][0]
  B01 = 1-B[0][0]
  B10 = B[1][0]
  B11 = 1-B[1][0]
  B20 = B[2][0]
  B21 = 1-B[2][0]
  C00 = C[0][0]
  C01 = 1-C[0][0]
  C10 = C[1][0]
  C11 = 1-C[1][0]
  C20 = C[2][0]
  C21 = 1-C[2][0]

  A_list = [[A00, A01], [A10, A11], [A20, A21]]
  B_list = [[B00, B01], [B10, B11], [B20, B21]]
  C_list = [[C00, C01], [C10, C11], [C20, C21]]

  opevec = []
  for a in range(3):
      for b in range(3):
          for c in range(3):
              for x in range(2):
                  for y in range(2):
                      for z in range(2):
                          opevec.append(A_list[a][x]*B_list[b][y]*C_list[c][z])
                          

  Ineq = np.dot(dualvec, opevec)

  return Ineq

def QuantumLimitBellFull332(ineq):
  def get_extra_monomials_fast():
    monos = []
    Aflat = ncp.flatten(A)
    Bflat = ncp.flatten(B)
    Cflat = ncp.flatten(C)
    
    ABC = [z for z in get_monomials(Aflat+Bflat+Cflat,3) if ncdegree(z)>=3]

    return monos[:] + ABC[:]

  Ineq = ineq

  A_config = [3,2,2]
  B_config = [2,2,2]
  C_config = [2,2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]


  substitutions = ncp.projective_measurement_constraints(A,B,C)
  moment_ineqs = []               
  moment_eqs = []                
  op_eqs = []                    
  op_ineqs = []                  
  extra_monos = get_extra_monomials_fast()

  level = 2
  ops = ncp.flatten([A,B,C])     

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -Ineq, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:],momentinequalities = moment_ineqs, extramonomials = extra_monos)
  sdp.solve('mosek')

  return sdp.dual


def HAgE332(ineq, violation):
  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C))

    return subs
  
  Ineq = ineq
  Vio = violation

  A_config = [3,2,2]
  B_config = [2,2,2]
  C_config = [2,2,2]

  # Operators in the problem Alice, Bob and Eve
  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]

  substitutions = get_subs()       
  moment_ineqs = []                
  moment_eqs = []                   
  op_eqs = []                     
  op_ineqs = []                  

  level = 3
  substitutions = ncp.projective_measurement_constraints(A,B,C)

  ops = ncp.flatten([A,B,C])        # Base monomials involved in problem
  obj = A[0][0]-A[0][1]
  score_con = [Ineq-Vio]

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:]+score_con[:],momentinequalities = moment_ineqs)
  sdp.solve('mosek')

  return sdp.dual, sdp.primal

# %%


def DualVectorFull422(rho, t0, t1, t2, t3, t4, t5, t6, t7, eta):

  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C,D))

    for a in ncp.flatten([A,B,C,D]):
        for z in Z[0]:
            subs.update({z*a : a*z, Dagger(z)*a : a*Dagger(z)})

    return subs

  def score_constraints(Rho, sys, eta):
    """
    Returns Holz score constraint
    """
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, b0, b1, c0, c1, d0, d1] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10
    d00 = 0.5*(1-(1-eta))*(id+cos(d0)*sz+sin(d0)*sx)
    d01 = id - d00
    d10 = 0.5*(1-(1-eta))*(id+cos(d1)*sz+sin(d1)*sx)
    d11 = id - d10


    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]
    D_meas = [[d00, d01], [d10, d11]]

    A_list = [[A[0][0], 1-A[0][0]], [A[1][0], 1-A[1][0]]]
    B_list = [[B[0][0], 1-B[0][0]], [B[1][0], 1-B[1][0]]]
    C_list = [[C[0][0], 1-C[0][0]], [C[1][0], 1-C[1][0]]]
    D_list = [[D[0][0], 1-D[0][0]], [D[1][0], 1-D[1][0]]]


    constraints = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    for x in range(2):
                        for y in range(2):
                            for z in range(2):
                                for w in range(2):
                                    constraints += [A_list[a][x]*B_list[b][y]*C_list[c][z]*D_list[d][w] - (rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z], D_meas[d][w])).tr().real]



    return constraints[:]

  def sys2vec(Rho, sys, eta):
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, b0, b1, c0, c1, d0, d1] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10
    d00 = 0.5*(1-(1-eta))*(id+cos(d0)*sz+sin(d0)*sx)
    d01 = id - d00
    d10 = 0.5*(1-(1-eta))*(id+cos(d1)*sz+sin(d1)*sx)
    d11 = id - d10


    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]
    D_meas = [[d00, d01], [d10, d11]]

    vec = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    for x in range(2):
                        for y in range(2):
                            for z in range(2):
                                for w in range(2):
                                    vec += [(rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z], D_meas[d][w])).tr().real]

    return vec

  def sdp_dual_vec(SDP):
    raw_vec = SDP.y_mat[-512:]
    vec = [raw_vec[2*k][0][0] - raw_vec[2*k + 1][0][0] for k in range(256)]
    return np.array(vec[:])

  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]
  Z_config = [3]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]
  Z = [Zz for Zz in ncp.generate_measurements(Z_config, 'Z')]

  substitutions = get_subs()         
  moment_ineqs = []                 
  moment_eqs = []                 
  op_eqs = []                       
  op_ineqs = []                      
  extra_monos = []

  op_ineqs += [1-Z[0][0]-Z[0][1]]
  op_ineqs += [Z[0][0]]
  op_ineqs += [Z[0][1]]

  sys = [pi/4, t0, t1, t2, t3, t4, t5, t6, t7]

  level = 3
  score_cons = []
  score_cons += score_constraints(rho, sys, eta)

  ops = ncp.flatten([A,B,C,D,Z])       
  obj = A[0][0]*Z[0][0]+A[0][1]*Z[0][1]           

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs,inequalities = op_ineqs, momentequalities = moment_eqs[:]+score_cons[:],momentinequalities = moment_ineqs, extramonomials = extra_monos)
  sdp.solve('mosek')
  Dualvec = sdp_dual_vec(sdp)

  sysvec = sys2vec(rho, sys, eta)
  Maxvio = np.dot(Dualvec, sysvec)
  np.set_printoptions(suppress=True)

  return sdp.dual, Dualvec, Maxvio

def BellIneqfromDualVecFull422(ineq):
  dualvec = ineq
  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]

  A00 = A[0][0]
  A01 = 1-A[0][0]
  A10 = A[1][0]
  A11 = 1-A[1][0]
  B00 = B[0][0]
  B01 = 1-B[0][0]
  B10 = B[1][0]
  B11 = 1-B[1][0]
  C00 = C[0][0]
  C01 = 1-C[0][0]
  C10 = C[1][0]
  C11 = 1-C[1][0]
  D00 = D[0][0]
  D01 = 1-D[0][0]
  D10 = D[1][0]
  D11 = 1-D[1][0]

  A_list = [[A00, A01], [A10, A11]]
  B_list = [[B00, B01], [B10, B11]]
  C_list = [[C00, C01], [C10, C11]]
  D_list = [[D00, D01], [D10, D11]]

  opevec = []
  for a in range(2):
      for b in range(2):
          for c in range(2):
              for d in range(2):
                  for x in range(2):
                      for y in range(2):
                          for z in range(2):
                              for w in range(2):
                                  opevec.append(A_list[a][x]*B_list[b][y]*C_list[c][z]*D_list[d][w])
                          

  Ineq = np.dot(dualvec, opevec)

  return Ineq

def QuantumLimitBellFull422(ineq):
  Ineq = ineq
  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]


  substitutions = ncp.projective_measurement_constraints(A,B,C,D)
  moment_ineqs = []              
  moment_eqs = []               
  op_eqs = []                
  op_ineqs = []                

  level = 3

  ops = ncp.flatten([A,B,C,D])    

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -Ineq, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:],momentinequalities = moment_ineqs)
  sdp.solve('mosek')

  return sdp.dual

def HAgE422(ineq, violation):
  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C,D))

    return subs
  
  Ineq = ineq
  Vio = violation

  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]

  substitutions = get_subs()      
  moment_ineqs = []               
  moment_eqs = []              
  op_eqs = []                  
  op_ineqs = []                 

  level = 3
  substitutions = ncp.projective_measurement_constraints(A,B,C,D)

  ops = ncp.flatten([A,B,C,D])    
  obj = A[0][0]-A[0][1]
  score_con = [Ineq-Vio]

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:]+score_con[:],momentinequalities = moment_ineqs)
  sdp.solve('mosek')

  return sdp.dual, sdp.primal


# %%


def DualVectorFull522(rho, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, eta):
  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C,D,E))

    for a in ncp.flatten([A,B,C,D,E]):
        for z in Z[0]:
            subs.update({z*a : a*z, Dagger(z)*a : a*Dagger(z)})

    return subs

  def score_constraints(Rho, sys, eta):
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, b0, b1, c0, c1, d0, d1, e0, e1] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10
    d00 = 0.5*(1-(1-eta))*(id+cos(d0)*sz+sin(d0)*sx)
    d01 = id - d00
    d10 = 0.5*(1-(1-eta))*(id+cos(d1)*sz+sin(d1)*sx)
    d11 = id - d10
    e00 = 0.5*(1-(1-eta))*(id+cos(e0)*sz+sin(e0)*sx)
    e01 = id - e00
    e10 = 0.5*(1-(1-eta))*(id+cos(e1)*sz+sin(e1)*sx)
    e11 = id - e10

    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]
    D_meas = [[d00, d01], [d10, d11]]
    E_meas = [[e00, e01], [e10, e11]]

    A_list = [[A[0][0], 1-A[0][0]], [A[1][0], 1-A[1][0]]]
    B_list = [[B[0][0], 1-B[0][0]], [B[1][0], 1-B[1][0]]]
    C_list = [[C[0][0], 1-C[0][0]], [C[1][0], 1-C[1][0]]]
    D_list = [[D[0][0], 1-D[0][0]], [D[1][0], 1-D[1][0]]]
    E_list = [[E[0][0], 1-E[0][0]], [E[1][0], 1-E[1][0]]]

    constraints = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    for e in range(2):
                        for x in range(2):
                            for y in range(2):
                                for z in range(2):
                                    for w in range(2):
                                        for v in range(2):
                                            constraints += [A_list[a][x]*B_list[b][y]*C_list[c][z]*D_list[d][w]*E_list[e][v] - (rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z], D_meas[d][w],E_meas[e][v])).tr().real]

    return constraints[:]

  def sys2vec(Rho, sys, eta):
    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [theta, a0, a1, b0, b1, c0, c1, d0, d1, e0, e1] = sys[:]
    rho = Rho

    a00 = 0.5*(1-(1-eta))*(id+cos(a0)*sz+sin(a0)*sx)
    a01 = id - a00
    a10 = 0.5*(1-(1-eta))*(id+cos(a1)*sz+sin(a1)*sx)
    a11 = id - a10
    b00 = 0.5*(1-(1-eta))*(id+cos(b0)*sz+sin(b0)*sx)
    b01 = id - b00
    b10 = 0.5*(1-(1-eta))*(id+cos(b1)*sz+sin(b1)*sx)
    b11 = id - b10
    c00 = 0.5*(1-(1-eta))*(id+cos(c0)*sz+sin(c0)*sx)
    c01 = id - c00
    c10 = 0.5*(1-(1-eta))*(id+cos(c1)*sz+sin(c1)*sx)
    c11 = id - c10
    d00 = 0.5*(1-(1-eta))*(id+cos(d0)*sz+sin(d0)*sx)
    d01 = id - d00
    d10 = 0.5*(1-(1-eta))*(id+cos(d1)*sz+sin(d1)*sx)
    d11 = id - d10
    e00 = 0.5*(1-(1-eta))*(id+cos(e0)*sz+sin(e0)*sx)
    e01 = id - e00
    e10 = 0.5*(1-(1-eta))*(id+cos(e1)*sz+sin(e1)*sx)
    e11 = id - e10

    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]
    D_meas = [[d00, d01], [d10, d11]]
    E_meas = [[e00, e01], [e10, e11]]

    vec = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d in range(2):
                    for e in range(2):
                        for x in range(2):
                            for y in range(2):
                                for z in range(2):
                                    for w in range(2):
                                        for v in range(2):
                                            vec += [(rho*qtp.tensor(A_meas[a][x], B_meas[b][y], C_meas[c][z], D_meas[d][w],E_meas[e][v])).tr().real]

    return vec

  def sdp_dual_vec(SDP):
    raw_vec = SDP.y_mat[-2048:]
    vec = [raw_vec[2*k][0][0] - raw_vec[2*k + 1][0][0] for k in range(1024)]
    return np.array(vec[:])

  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]
  E_config = [2,2]
  Z_config = [3]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]
  E = [Em for Em in ncp.generate_measurements(E_config, 'E')]
  Z = [Zz for Zz in ncp.generate_measurements(Z_config, 'Z')]

  substitutions = get_subs()      
  moment_ineqs = []             
  moment_eqs = []               
  op_eqs = []                    
  op_ineqs = []                
  extra_monos = []

  op_ineqs += [1-Z[0][0]-Z[0][1]]
  op_ineqs += [Z[0][0]]
  op_ineqs += [Z[0][1]]

  sys = [pi/4, t0, t1, t2, t3, t4, t5, t6, t7, t8, t9]

  level = 3
  score_cons = []
  score_cons += score_constraints(rho, sys, eta)

  ops = ncp.flatten([A,B,C,D,E,Z])      
  obj = A[0][0]*Z[0][0]+A[0][1]*Z[0][1]      

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs,inequalities = op_ineqs, momentequalities = moment_eqs[:]+score_cons[:],momentinequalities = moment_ineqs, extramonomials = extra_monos)
  sdp.solve('mosek')
  Dualvec = sdp_dual_vec(sdp)

  sysvec = sys2vec(rho, sys, eta)
  Maxvio = np.dot(Dualvec, sysvec)
  np.set_printoptions(suppress=True)


  return sdp.dual, Dualvec, Maxvio

def BellIneqfromDualVecFull522(ineq):
  dualvec = ineq
  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]
  E_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]
  E = [Em for Em in ncp.generate_measurements(E_config, 'E')]

  A00 = A[0][0]
  A01 = 1-A[0][0]
  A10 = A[1][0]
  A11 = 1-A[1][0]
  B00 = B[0][0]
  B01 = 1-B[0][0]
  B10 = B[1][0]
  B11 = 1-B[1][0]
  C00 = C[0][0]
  C01 = 1-C[0][0]
  C10 = C[1][0]
  C11 = 1-C[1][0]
  D00 = D[0][0]
  D01 = 1-D[0][0]
  D10 = D[1][0]
  D11 = 1-D[1][0]
  E00 = E[0][0]
  E01 = 1-E[0][0]
  E10 = E[1][0]
  E11 = 1-E[1][0]

  A_list = [[A00, A01], [A10, A11]]
  B_list = [[B00, B01], [B10, B11]]
  C_list = [[C00, C01], [C10, C11]]
  D_list = [[D00, D01], [D10, D11]]
  E_list = [[E00, E01], [E10, E11]]

  opevec = []
  for a in range(2):
      for b in range(2):
          for c in range(2):
              for d in range(2):
                  for e in range(2):
                      for x in range(2):
                          for y in range(2):
                              for z in range(2):
                                  for w in range(2):
                                      for v in range(2):
                                          opevec.append(A_list[a][x]*B_list[b][y]*C_list[c][z]*D_list[d][w]*E_list[e][v])
                          

  Ineq = np.dot(dualvec, opevec)

  return Ineq

def QuantumLimitBellFull522(ineq):
  Ineq = ineq
  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]
  E_config = [2,2]

  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]
  E = [Em for Em in ncp.generate_measurements(E_config, 'E')]

  substitutions = ncp.projective_measurement_constraints(A,B,C,D,E)
  moment_ineqs = []                
  moment_eqs = []                 
  op_eqs = []                      
  op_ineqs = []                     
  extra_monos = []

  level = 3

  ops = ncp.flatten([A,B,C,D,E])      

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -Ineq, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:],momentinequalities = moment_ineqs, extramonomials = extra_monos)
  sdp.solve('mosek')

  return sdp.dual

def HAgE522(ineq, violation):
  def get_subs():
    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C,D,E))

    return subs
  
  Ineq = ineq
  Vio = violation

  A_config = [3,2]
  B_config = [2,2]
  C_config = [2,2]
  D_config = [2,2]
  E_config = [2,2]

  # Operators in the problem Alice, Bob and Eve
  A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
  B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
  C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
  D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]
  E = [Em for Em in ncp.generate_measurements(E_config, 'E')]

  substitutions = get_subs()         
  moment_ineqs = []                  
  moment_eqs = []                  
  op_eqs = []                        
  op_ineqs = []                    

  level = 3
  substitutions = ncp.projective_measurement_constraints(A,B,C,D,E)

  ops = ncp.flatten([A,B,C,D,E])   
  obj = A[0][0]-A[0][1]
  score_con = [Ineq-Vio]

  sdp = ncp.SdpRelaxation(ops)
  sdp.get_relaxation(level, objective = -obj, substitutions = substitutions,equalities = op_eqs, momentequalities = moment_eqs[:]+score_con[:],momentinequalities = moment_ineqs)
  sdp.solve('mosek')

  return sdp.dual, sdp.primal

# %%

"""
(3,2,2) scenario
ineq322 = [ -291.2234397,   159.0650671,   159.06506739, -144.64680386,
  1146.31604506, -701.37515042, -701.37515392, 1235.67246433,
   149.17140106, -270.27218435, -180.49600273,  197.61381478,
    80.76864952,  -56.3241026,   -54.65698152,   78.91729727,
   149.17140157, -180.4960024,  -270.27218582,  197.61381552,
    80.76864907,  -54.65698112,  -56.32410244,   78.91729851,
  1288.66629865,-2489.56060419,-2489.56062366,  933.61532167,
  -128.78531443,  167.86438927,  167.8643892,  -133.40503198,
    37.17027426,  -55.64458459,  -55.64458425,  -28.40618076,
    37.80090779,  -49.50815185,  -49.50815261,  234.40163845,
   241.20307615, -299.82376641,-1103.21270384,  253.58320893,
    35.8036216,   -47.55036452,   58.96079317,   55.20571166,
   241.20307561,-1103.2127068,  -299.82376456,  253.58320867,
    35.80362163,   58.96079359,  -47.55036532,   55.20571111,
   -23.942768,    -66.79954408,  -66.79954379,   52.17269908,
   248.75793126,  -75.85313777,  -75.85313822,   84.78524924]
"""
# %%
theta0 = pi/2
theta1 = 0
theta2 = 2*pi/3
theta3 = pi/3
theta4 = 2*pi/3
theta5 = pi/3
eta = 1
W3 = (1/sqrt(3)*(qtp.ket('001')+qtp.ket('010')+qtp.ket('100'))).proj()
guess, ineq322, maxvio, guess_primal = DualVectorFull322(W3, theta0, theta1, theta2, theta3, theta4, theta5, eta)
print(guess)
print(ineq322)
print(maxvio)
print(guess_primal)

# %%


"""
(3,3,2) scenario
ineq332 = [    0.24730002,   13.08001226,   13.08001232,  -72.98247603,
    -5.80077975,  -22.87391229,  -22.87390973,  170.0974694,
    76.61504244,  -43.96894459,  -47.51182638,    6.4409596,
   -52.98690333,   14.7944281,    14.38108145,   36.41386888,
   -86.00140655,  214.38032464,   22.51342758,  -93.96884678,
     6.93697936,  -40.57176309,   -3.91329605,   78.41571414,
    76.61504019,  -47.51182769,  -43.9689435,     6.44096075,
   -52.98689921,   14.38108023,   14.79442814,   36.41386671,
   196.61304183,  -97.51192941,  -97.51192179,   31.03059564,
  -100.76423985,   34.58151819,   34.58151665,   16.53032152,
   -39.86661135,   64.52031506,   -0.27673446,  -35.50208349,
    27.96390544,  -80.52181551,  -24.22760577,  204.14943379,
   -86.00140351,   22.51342716,  214.38030502,  -93.96884356,
     6.93697772,   -3.91329508,  -40.57175717,   78.41570953,
   -39.86660836,   -0.27673576,   64.52031503,  -35.50208388,
    27.96390266,  -24.22760395,  -80.52181239,  204.14944643,
   -30.03521404,   -7.20116509,   -7.2011657,    24.81588485,
   -55.65061119,   61.99390223,   61.99390412,  -34.04738417,
    92.22465002,  -20.68178771,  -20.68178893,   15.66183449,
  -104.00324639,   10.9948303,    10.99483353,    6.79622663,
   173.3305845,   -33.9807541,  -231.12271266,  186.3570318,
   -95.36071569,    7.69565112,   68.77994777,  -36.31928025,
   -16.42704434,   88.78447194,  120.05316098, -142.4461141,
   -37.72815208,  -17.36827444,  -65.60982383,  116.22782096,
   173.33057701, -231.12268861,  -33.98075456,  186.35702788,
   -95.36070763,   68.77993857,    7.6956522,   -36.31927883,
    24.24468041,  -34.60004282,  -34.60004369,  221.08132045,
    -9.87726271,    2.06510337,    2.06510475,  -30.7347312,
   124.72978529, -168.67367545,  -18.69793487,   98.75911706,
  -247.75486246,  130.8785816,    -4.77509029,  -20.07111978,
   -16.42704616,  120.05316984,   88.78447391, -142.44611616,
   -37.72815061,  -65.60982588,  -17.36827201,  116.22780432,
   124.72977964,  -18.69793434, -168.67367461,   98.7591186,
  -247.75485017,   -4.77509056,  130.87858825,  -20.07111937,
   -29.88285024,  275.2265224,   275.2265301, -1154.79747461,
   -54.08618174,  -40.03404011,  -40.03404055,  433.67149077,
    47.448505,    -17.49969562,  -17.49969572,   -7.46052263,
   -55.91143461,    7.99039706,    7.99039926,   33.02131482,
    99.82551637,  -42.23255958,  -63.29111302,   24.58951477,
   -67.39269562,   13.52517971,   23.66329706,   15.68587455,
   -20.6847335,    52.62536626,   27.46058497,  -69.94995728,
   -32.28897784,   -6.48891162,   -7.9162563,    60.80003071,
    99.82551538,  -63.29111259,  -42.23255861,   24.58951421,
   -67.39269146,   23.66329452,   13.5251799,    15.68587307,
   106.17735206,  -67.83561064,  -67.83560949,   43.01656779,
   -63.47156299,   22.06176303,   22.06176333,    7.75935143,
    20.04886922,   -8.24202359,  -14.05451381,    0.6051227,
   -30.69435246,    1.27852292,   -9.1957918,    45.20399258,
   -20.68473389,   27.46058536,   52.62536645,  -69.94995765,
   -32.28897827,   -7.91625593,   -6.48890916,   60.80002711,
    20.04886905,  -14.05451371,   -8.24202292,    0.60512215,
   -30.69435252,   -9.19579173,    1.27852316,   45.2039934,
   -43.08970012,   53.73916912,   53.73916931,  -71.15640029,
   -39.21414259,   -2.94970345,   -2.94970349,   54.0999389]
"""
# %%
theta0 = pi/2
theta1 = 0
theta2 = pi/4
theta3 = 2*pi/3
theta4 = pi/3
theta5 = pi
theta6 = 2*pi/3
theta7 = pi/3
theta8 = pi
eta = 1

W3 = (1/sqrt(3)*(qtp.ket('001')+qtp.ket('010')+qtp.ket('100'))).proj()
guess, ineq332, maxvio = DualVectorFull332(W3, theta0, theta1, theta2, theta3, theta4, theta5, theta6, theta7, theta8, eta)
print(guess)
print(ineq332)
print(maxvio)
print(QuantumLimitBellFull332(BellIneqfromDualVecFull332(ineq332)))
# %%

"""
(4,2,2) scenario
ineq422 = [ -175.49979561,  157.36387971,  157.36387888,  -61.25492748,
   157.36387961,  -61.25492707,  -61.25492792,  -81.62718316,
    31.90619114,  -45.09355481,  -45.09355601,  -21.088979,
   -45.09355595,  -21.08897466,  -21.08897635,  395.60839998,
   -20.8051056,    13.39016428,  182.78722433,  -74.30037771,
   182.78722604,  -74.30037761, -440.49374017,   55.6087008,
    84.97598157, -102.48241753, -167.08224398,   62.33648346,
  -167.08223651,   62.33648333,   92.22341391,   84.09981412,
   -20.80510422,  182.78722367,   13.3901625,   -74.30037697,
   182.78722211, -440.49376379,  -74.30037679,   55.60870222,
    84.97598331, -167.08224806, -102.48242083,   62.33648514,
  -167.08224589,   92.22341977,   62.33648528,   84.09981869,
    76.17621381,   42.00445812,   42.00445689, -113.98168574,
    84.86308456, -186.7387738,  -186.73876425,  150.88912968,
    70.58039374, -143.28141578, -143.28141522,   93.02673331,
  -419.39548683,  211.81234222,  211.8123379,    -5.68092586,
   -20.8051041,   182.78722395,  182.78722225, -440.49374858,
    13.39016269,  -74.30037679,  -74.30037727,   55.60870156,
    84.97598234, -167.08223648, -167.08224179,   92.22341219,
  -102.4824197,    62.33648479,   62.33648352,   84.09980885,
    76.1762134,    42.00445711,   84.86308897, -186.73877651,
    42.0044561,  -113.98168394, -186.73877234,  150.88913525,
    70.58039595, -143.28141249, -419.39551001,  211.81233768,
  -143.2814142,    93.0267328,   211.81234177,   -5.68092359,
    76.17621213,   84.86308512,   42.00445742, -186.73876582,
    42.00445711, -186.73876982, -113.98168617,  150.88913156,
    70.58039472, -419.39549185, -143.28141391,  211.81234075,
  -143.28141586,  211.81234094,   93.0267343,    -5.68092021,
   514.8467338,   -45.19161526,  -45.1916104,   -48.57649949,
   -45.19161473,  -48.57649708,  -48.57649941,   72.2843877,
   -36.31811522,  -91.06051606,  -91.06051742,  136.54283671,
   -91.06051702,  136.5428351,   136.54283621,  -32.73191857,
  -415.07707581,  152.14283318,  152.14283257, -222.52443181,
   152.14283195, -222.52442659, -222.52442908,   94.04952193,
    97.83583395,  -42.04456982,  -42.04457085,   69.81723234,
   -42.04457037,   69.81723449,   69.81723234,   22.18940147,
     9.45364057,  -80.16750954,   26.82233404,  -56.51491577,
    26.82233394,  -56.51491391, -735.02800131,  226.96458195,
    48.96300511,   -2.637244,    -20.32984435,   45.61506229,
   -20.32984081,   45.61506,     125.95778549,  -16.20912961,
     9.45364328,   26.8223317,   -80.16751333,  -56.51491372,
    26.82233197, -735.02799477,  -56.51491368,  226.96458084,
    48.96300522,  -20.32984474,   -2.63724504,   45.61506228,
   -20.32984491,  125.957787,     45.61506288,  -16.20912675,
   350.079653,   -196.21951307, -196.2195157,     8.32740927,
 -1257.23904548,   43.33492589,   43.33492667,   51.04571699,
   -37.40360902,   68.11535895,   68.11535905,  -22.01967786,
   151.24853989,  -33.86579539,  -33.86579294,   65.40392437,
     9.45364338,   26.82233308,   26.82233265, -735.02800406,
   -80.16751254,  -56.51491317,  -56.51491412,  226.96457424,
    48.96300535,  -20.32984097,  -20.32984358,  125.95778304,
    -2.63724472,   45.6150607,    45.61506024,  -16.20913476,
   350.07965444, -196.21951166,-1257.23905599,   43.33492653,
  -196.21951575,    8.32741048,   43.33492742,   51.04571481,
   -37.40360511,   68.11535917,  151.24854,     -33.86579717,
    68.11535884,  -22.01968007,  -33.86579696,   65.40392467,
   350.07965629,-1257.23903569, -196.21951347,   43.33492646,
  -196.21951289,   43.33492621,    8.32740864,   51.04571863,
   -37.40360812,  151.24853822,   68.11535946,  -33.86579273,
    68.11535772,  -33.86579403,  -22.01967823,   65.40392313,
   307.99484325, -915.23222908, -915.23224075,  160.20279165,
  -915.23223746,  160.20279018,  160.20279099,  -67.43462854,
    -8.76760725,  102.17412327,  102.17412943,  -61.62513911,
   102.17412359,  -61.62513922,  -61.6251392,   116.45313401]
"""
theta0 = pi/2
theta1 = 0
theta2 = 2*pi/3
theta3 = pi/3
theta4 = 2*pi/3
theta5 = pi/3
theta6 = 2*pi/3
theta7 = pi/3
eta = 1
W4 = (1/sqrt(4)*(qtp.ket('1000')+qtp.ket('0100')+qtp.ket('0010')+qtp.ket('0001'))).proj()

guess, ineq422, maxvio = DualVectorFull422(W4, theta0, theta1, theta2, theta3, theta4, theta5, theta6, theta7, eta)
print(guess)
print(ineq422)
print(maxvio)
print(QuantumLimitBellFull422(BellIneqfromDualVecFull422(ineq422)))

# %%


"""
(5,2,2) scenario
ineq522 = [  254.28901891, -164.66644494, -164.66644973,  218.49460369,
  -164.66647219,  218.49456543,  218.49457903, -286.84707495,
  -164.66644689,  218.49456452,  218.49460836, -286.84702594,
   218.49453663, -286.84714888, -286.84712723,  111.03237202,
  -733.15312765,  144.32171716,  144.32172577, -159.55353257,
   144.32176234, -159.55357078, -159.55361179,  158.92286353,
   144.32173707, -159.55349973, -159.55355332,  158.92271371,
  -159.55354633,  158.92261986,  158.92270758,  103.78167443,
    47.21205571,   -0.83176134,   55.61687141,  -24.78956325,
    55.61681555,  -24.78954233,   26.52088186,  -56.81830452,
    55.6168133,   -24.78952563,   26.52092631,  -56.81831765,
    26.52089357,  -56.81836533, -311.65580594,  121.82208901,
   -49.40987275, -113.36710772,   30.3692391,   -40.34723393,
    30.36926335,  -40.34725665, -126.51933585,  125.84382711,
    30.36928468,  -40.34724916, -126.51941801,  125.84383047,
  -126.51952299,  125.84386216,  241.10184797,   53.60040618,
    47.21206249,   55.6168712,    -0.83176944,  -24.78956103,
    55.61681912,   26.52086806,  -24.78954003,  -56.81829401,
    55.61684018,   26.52092504,  -24.78953036,  -56.81833694,
    26.5208712,  -311.65587216,  -56.81833581,  121.8220966,
   -49.40986962,   30.36923414, -113.36710366,  -40.34723381,
    30.36923815, -126.51930876,  -40.34725848,  125.84382444,
    30.36925659, -126.51939,     -40.3472588,   125.84384667,
  -126.51943794,  241.10176329,  125.84384509,   53.60043681,
    15.68054596,   90.46349406,   90.46348611, -122.86566331,
   199.81861159,  -82.08533127,  -82.08531787,   -2.04672569,
   199.8186985,   -82.08529336,  -82.08532019,   -2.04674951,
  -175.4388354,   -33.6713945,   -33.67135038,   93.66461009,
    96.79012453, -120.41667234, -120.41667007,  -34.87388245,
   -92.21800945,    3.43419782,    3.43420064,   72.37316753,
   -92.21803942,    3.43418351,    3.43418931,   72.37319588,
   -66.14378921,  149.24900088,  149.24892781,   36.54653726,
    47.21201424,   55.61688384,   55.61689174,   26.52086047,
    -0.83173918,  -24.78959082,  -24.78959397,  -56.81826866,
    55.61683042,   26.52087639,   26.52085862, -311.65593296,
   -24.78955747,  -56.81833781,  -56.81828568,  121.82217896,
   -49.40982055,   30.36920845,   30.36918838, -126.51923538,
  -113.36713224,  -40.34723541,  -40.34723251,  125.84378327,
    30.36925044, -126.51944938, -126.51940242,  241.10184055,
   -40.34724413,  125.843823,    125.84379288,   53.60042485,
    15.68055042,   90.46344958,  199.81868262,  -82.08530171,
    90.46341853, -122.86558469,  -82.08530024,   -2.04676934,
   199.81861369,  -82.08530636, -175.43903951,  -33.67130707,
   -82.08530689,   -2.04678339,  -33.67119772,   93.66456061,
    96.7901295,  -120.41664945,  -92.2180429,     3.43423545,
  -120.41664408,  -34.87392565,    3.43420496,   72.37315178,
   -92.21810791,    3.43419178,  -66.14369463,  149.24894838,
     3.43416906,   72.37321642,  149.24891442,   36.54652465,
    15.68055052,  199.81867435,   90.46345699,  -82.08530236,
    90.46342941,  -82.08530992, -122.8656017,    -2.04675855,
   199.81857782, -175.43900906,  -82.08530528,  -33.67130466,
   -82.08528218,  -33.67123805,   -2.04675911,   93.66456087,
    96.79011119,  -92.21802557, -120.4166555,     3.43423819,
  -120.4166527,     3.43420895,  -34.87392073,   72.37313994,
   -92.21806466,  -66.14371625,    3.43418894,  149.24891738,
     3.43416913,  149.24896299,   72.3731863,    36.54653027,
    44.23892543,  153.97783893,  153.97784773, -143.21310036,
   153.97778281, -143.21308246, -143.21308378,   12.32491828,
   296.52340348, -259.60580765, -259.60580655,   78.68586514,
  -259.60540093,   78.68577709,   78.6858025,    10.68840035,
   207.40142897, -199.98003934, -199.98003742,   54.89008807,
  -199.97999271,   54.89003013,   54.89003745,  -18.6069661,
  -434.18546829,   92.18499412,   92.18497651,   46.70472169,
    92.18494437,   46.70476313,   46.70474324,   61.55837482,
    47.21203578,   55.61684492,   55.61686949,   26.52093065,
    55.61679294,   26.52089814,   26.52089027, -311.65596989,
    -0.83174452,  -24.78955425,  -24.78955856,  -56.81832484,
   -24.78953665,  -56.81835511,  -56.81833279,  121.82217381,
   -49.40986245,   30.36926396,   30.36924258, -126.51940253,
    30.36928338, -126.51954426, -126.51948718,  241.10200404,
  -113.3671027,   -40.34724342,  -40.34725216,  125.84382587,
   -40.34726364,  125.84384861,  125.84384167,   53.60044785,
    15.68051521,   90.46347215,  199.81877503,  -82.0853018,
   199.81863043,  -82.08533354, -175.43896023,  -33.67133225,
    90.46345845, -122.86558823,  -82.085305,     -2.04678312,
   -82.08531463,   -2.04678122,  -33.67128899,   93.66460063,
    96.7901602,  -120.41666351,  -92.21810892,    3.43421991,
   -92.21814213,    3.43418338,  -66.14367747,  149.24892179,
  -120.41665095,  -34.87390605,    3.43420475,   72.37316807,
     3.43418067,   72.37320459,  149.24899679,   36.5464694,
    15.68056114,  199.81874626,   90.46344396,  -82.08530887,
   199.81856721, -175.43901743,  -82.08530405,  -33.6712918,
    90.46344086,  -82.08528765, -122.86557398,   -2.04679329,
   -82.08529878,  -33.67129087,   -2.04677262,   93.66456629,
    96.79013716,  -92.21809988, -120.4166668,     3.43422955,
   -92.21810149,  -66.14368135,    3.43419005,  149.24888514,
  -120.41665747,    3.43421028,  -34.87390816,   72.3731616,
     3.43418257,  149.24897839,   72.37318128,   36.54650168,
    44.23893391,  153.97790123,  153.97785506, -143.2131316,
   296.52359523, -259.60600001, -259.60583449,   78.68590263,
   153.97783891, -143.2130936,  -143.21309373,   12.32491283,
  -259.60567449,   78.68583115,   78.685825,     10.6884012,
   207.40144524, -199.98013092, -199.9801102,    54.89011358,
  -434.18562723,   92.18503882,   92.18499193,   46.70467701,
  -199.98005611,   54.8900691,    54.8900695,   -18.60696699,
    92.18499956,   46.70473485,   46.70473217,   61.55833258,
    15.68051888,  199.81870233,  199.81867149, -175.43915074,
    90.4634108,   -82.08532081,  -82.08528543,  -33.67118121,
    90.46342939,  -82.08530241,  -82.0852975,   -33.67123576,
  -122.86553127,   -2.04680711,   -2.04679634,   93.6645485,
    96.79015961,  -92.21818399,  -92.2181518,   -66.14357999,
  -120.41663835,    3.43419904,    3.43418932,  149.2488957,
  -120.41662837,    3.43421255,    3.43420081,  149.24896746,
   -34.87394288,   72.37318558,   72.37318103,   36.54650945,
    44.23894161,  153.97778852,  296.52310731, -259.60563792,
   153.97772568, -143.21306485, -259.60522607,   78.68576455,
   153.97776715, -143.21305807, -259.60545989,   78.68579656,
  -143.21303773,   12.32489047,   78.68573148,   10.68843639,
   207.40133522, -199.98012196, -434.18528325,   92.18500883,
  -199.98005665,   54.89007192,   92.1849419,    46.70473373,
  -199.98004997,   54.89009144,   92.18500225,   46.70475862,
    54.89003561,  -18.60695169,   46.70476377,   61.55835548,
    44.23891217,  296.52313609,  153.97780348, -259.60562702,
   153.9777853,  -259.60537668, -143.21307551,   78.68580695,
   153.97777753, -259.60545545, -143.21306081,   78.68578598,
  -143.21304917,   78.68574465,   12.32490778,   10.6883973,
   207.40136579, -434.18532527, -199.98010175,   92.18498171,
  -199.98005714,   92.18496098,   54.8900654,    46.70472552,
  -199.98003956,   92.18500365,   54.89007327,   46.70476466,
    54.89003461,   46.7047727,   -18.60695923,   61.5583626,
    63.96122795,  264.73438051,  264.73441713, -465.20922574,
   264.73482859, -465.20961639, -465.20949156,  275.84138465,
   264.73464046, -465.20941555, -465.20945825,  275.84138851,
  -465.20967965,  275.8414009,   275.84138457, -220.89267576,
   321.98216952, -786.69759681, -786.69769062,  327.35385375,
  -786.69787402,  327.35390323,  327.35386097, -122.91342793,
  -786.69756167,  327.35394906,  327.35392374, -122.9134137,
   327.35395246, -122.91344557, -122.91344579,  186.84467963,
   135.94548583, -116.26244262, -116.26245478,   85.25693522,
  -116.26239937,   85.25691631,   85.25691965, -129.23351099,
  -116.26239069,   85.2569246,    85.25692563, -129.23350954,
    85.25691432, -129.23352634, -129.23350966,  127.10534457,
  -338.0266864,    99.63490947,   99.63492617,  -49.00954022,
    99.63488742,  -49.00956722,  -49.00958999,   54.41374562,
    99.6348771,   -49.00952814,  -49.00954199,   54.41368097,
   -49.00956354,   54.41356885,   54.41363295,   89.27451164,
    31.2912616,   -16.22077467,   64.16172685,  -92.60730153,
    64.1617271,   -92.60727059,  -87.04801498,   48.57401664,
    64.16172723,  -92.60725346,  -87.04801474,   48.5740154,
   -87.04803595,   48.57401739, -149.78809106,  146.2925525,
   -33.20776934,  -93.94546967,   22.31693416,   22.46661251,
    22.31690542,   22.46658501,   -4.60228309,    9.72290403,
    22.3169229,    22.46659625,   -4.60229667,    9.72289888,
    -4.60238571,    9.72287619,  111.57176285,   35.53340461,
    31.29125263,   64.16173114,  -16.22077541,  -92.60729491,
    64.16172156,  -87.04801551,  -92.60726272,   48.57401399,
    64.16173111,  -87.04800616,  -92.6072599,    48.57401459,
   -87.04802873, -149.78810025,   48.57402157,  146.29253493,
   -33.20775108,   22.31692536,  -93.94547484,   22.46660679,
    22.31688796,   -4.60227569,   22.46657904,    9.72292049,
    22.31691731,   -4.60228314,   22.46658496,    9.72289875,
    -4.6023474,   111.57172329,    9.72289172,   35.53341332,
    48.15639762,   47.46638566,   47.46639007, -183.20013142,
    96.22656487, -122.05450031, -122.05449366,   73.89104368,
    96.22657129, -122.05448794, -122.05450205,   73.89104539,
 -1705.16660734,  120.43749231,  120.43749174,   68.28417845,
    61.31518447,  -73.08543568,  -73.08544597,    4.49500609,
   -17.87303582,   35.8226624,    35.82267796,   -3.35780706,
   -17.87302481,   35.82267363,   35.82266604,   -3.35781432,
   122.93822792,  -13.20487266,  -13.20485726,   59.70451009,
    31.29129208,   64.16171203,   64.16170741,  -87.04798581,
   -16.2207725,   -92.60729389,  -92.60729814,   48.57400103,
    64.16171835,  -87.04801265,  -87.04801474, -149.78811888,
   -92.60725724,   48.57400601,   48.57401526,  146.29257529,
   -33.20778902,   22.31692967,   22.31691972,   -4.60225312,
   -93.94546831,   22.46657856,   22.46657819,    9.72292256,
    22.31691551,   -4.60236821,   -4.60234932,  111.57174181,
    22.46656838,    9.72289014,    9.7229082,    35.5334585,
    48.15643622,   47.46637014,   96.22655537, -122.05447185,
    47.46635228, -183.20006,    -122.05448546,   73.89098713,
    96.22652046, -122.05445249,-1705.16602067,  120.43747814,
  -122.05447127,   73.89101822,  120.43750742,   68.28419961,
    61.31515463,  -73.08544184,  -17.87302034,   35.82270496,
   -73.08544723,    4.49498497,   35.82269123,   -3.35780968,
   -17.87308386,   35.82264666,  122.93817043,  -13.20482164,
    35.82263857,   -3.35780952,  -13.20473944,   59.70451143,
    48.15642122,   96.22656105,   47.46637987, -122.05447218,
    47.46635209, -122.05448654, -183.20006649,   73.89099342,
    96.22652668,-1705.1658336,  -122.05446141,  120.437475,
  -122.05446514,  120.43750169,   73.89102417,   68.28417158,
    61.31515231,  -17.87301581,  -73.08545038,   35.82270922,
   -73.08544418,   35.82268262,    4.49498275,   -3.35781222,
   -17.87307177,  122.93816549,   35.82265553,  -13.20482325,
    35.82265706,  -13.20475796,   -3.35780836,   59.70445347,
   176.77651815,   -6.09838193,   -6.09837289,  -58.94408509,
    -6.09840276,  -58.94409238,  -58.94409177,  -21.54403737,
  -163.61737217,  -99.413711,    -99.4137218,    97.95083204,
   -99.41368439,   97.95081089,   97.95080234,   46.17505766,
    64.39103186,  -20.71150167,  -20.71150403,  -14.07953409,
   -20.71149201,  -14.07956566,  -14.07956738,   15.23343768,
   109.21382489,   -7.37614821,   -7.37615467,   29.85554971,
    -7.37605306,   29.85552725,   29.85552789,   25.18090933,
    31.291283,     64.16171189,   64.1617098,   -87.04798345,
    64.16171536,  -87.04801673,  -87.04801438, -149.78811807,
   -16.22075831,  -92.60728314,  -92.60729434,   48.57399731,
   -92.60726186,   48.57399903,   48.57401078,  146.29257705,
   -33.2078009,    22.31694776,   22.31695063,   -4.60230569,
    22.3169148,    -4.60241251,   -4.60238144,  111.57182246,
   -93.94546438,   22.46659488,   22.46659273,    9.72291281,
    22.46657803,    9.72290157,    9.72290044,   35.53346152,
    48.15640561,   47.46638861,   96.22656768, -122.05448127,
    96.22653655, -122.05447704,-1705.16619209,  120.43748674,
    47.4663801,  -183.20006591, -122.05449742,   73.89099676,
  -122.0544873,    73.89101698,  120.43750903,   68.28419055,
    61.31517146,  -73.08545207,  -17.87303746,   35.82270086,
   -17.87311496,   35.82263125,  122.93825884,  -13.20484887,
   -73.08544508,    4.49500182,   35.82269219,   -3.35781208,
    35.82265303,   -3.35780681,  -13.20478184,   59.70452276,
    48.15643147,   96.2265436,    47.46636039, -122.05445149,
    96.22650779,-1705.16548706, -122.05444258,  120.43746805,
    47.46634887, -122.05445594, -183.20002935,   73.8909733,
  -122.05445373,  120.43748072,   73.89100659,   68.28419307,
    61.31517403,  -17.87302558,  -73.08545138,   35.82268466,
   -17.87309098,  122.93819252,   35.82263942,  -13.20482653,
   -73.08543389,   35.82268675,    4.49499139,   -3.3578087,
    35.82264572,  -13.20476632,   -3.35780418,   59.70447367,
   176.77653133,   -6.0983916,    -6.09839631,  -58.94406306,
  -163.6173858,   -99.41371399,  -99.41370171,   97.95081472,
    -6.09840261,  -58.944072,    -58.9440731,   -21.54404895,
   -99.41368362,   97.95079387,   97.95079483,   46.17507191,
    64.39104121,  -20.71149995,  -20.71151422,  -14.07955638,
   109.21387815,   -7.37618716,   -7.37615686,   29.85554117,
   -20.71148943,  -14.07956195,  -14.07956933,   15.23343628,
    -7.37610411,   29.85556621,   29.85555194,   25.18091116,
    48.15643721,   96.22652617,   96.22652724,-1705.16565955,
    47.46635999, -122.05447166, -122.05447104,  120.43750474,
    47.46637121, -122.05446518, -122.05447221,  120.43750205,
  -183.20001979,   73.8909801,    73.89099053,   68.28418847,
    61.31514202,  -17.87310466,  -17.87309419,  122.93821349,
   -73.08545834,   35.82265485,   35.82268196,  -13.20473675,
   -73.08544446,   35.82268322,   35.82268108,  -13.20473592,
     4.49498129,   -3.35781309,   -3.35782028,   59.704439,
   176.77655819,   -6.09840814, -163.6173696,   -99.41370646,
    -6.09843115,  -58.9440414,   -99.41367726,   97.95080002,
    -6.09841609,  -58.94404069,  -99.41368566,   97.95080501,
   -58.94405011,  -21.54405587,   97.95078421,   46.17503277,
    64.39097859,  -20.71155121,  109.21374618,   -7.37607154,
   -20.7115345,   -14.07956909,   -7.37597836,   29.85551562,
   -20.71151876,  -14.07955268,   -7.37602412,   29.85554655,
   -14.07957565,   15.23345023,   29.85552061,   25.18096962,
   176.77654175, -163.61736351,   -6.09839916,  -99.4137133,
    -6.09842026,  -99.41369124,  -58.9440519,    97.95082439,
    -6.09841496,  -99.41368148,  -58.94404692,   97.95080533,
   -58.94405612,   97.95079442,  -21.54404106,   46.17502421,
    64.39097798,  109.21374292,  -20.71154034,   -7.37607744,
   -20.71150711,   -7.3760126,   -14.07957549,   29.85550817,
   -20.71150787,   -7.37602607,  -14.0795588,    29.85553927,
   -14.07958336,   29.85551736,   15.23343951,   25.18092308,
   312.64895038, -273.675957,   -273.67594569,  100.68739312,
  -273.67598837,  100.68740977,  100.68741182,  -61.16798806,
  -273.6759862,   100.68742407,  100.68741922,  -61.16799374,
   100.68743863,  -61.16803606,  -61.16803962,   88.32395796,
    67.41410868,  105.84811024,  105.8481143,  -144.13394973,
   105.8483196,  -144.13405836, -144.13403972,  168.81716292,
   105.84825611, -144.13398022, -144.13401169,  168.81722135,
  -144.13408189,  168.81720971,  168.81721957, -109.91217948]
"""
theta0 = pi/2
theta1 = 0
theta2 = 2*pi/3
theta3 = pi/3
theta4 = 2*pi/3
theta5 = pi/3
theta6 = 2*pi/3
theta7 = pi/3
theta8 = 2*pi/3
theta9 = pi/3
eta = 1
W5 = (1/sqrt(5)*(qtp.ket('10000')+qtp.ket('01000')+qtp.ket('00100')+qtp.ket('00010')+qtp.ket('00001'))).proj()

np.set_printoptions(threshold=np.inf)
guess, ineq522, maxvio = DualVectorFull522(W5, theta0, theta1, theta2, theta3, theta4, theta5, theta6, theta7, theta8, theta9, eta)
print(guess)
print(ineq522)
print(maxvio)
# print(QuantumLimitBellFull522(BellIneqfromDualVecFull522(ineq522)))


# %%