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
from scipy.optimize import minimize

# %%

def cond_ent(joint, marg):

    hab, hb = 0.0, 0.0

    for prob in joint:
        if 0.0 < prob < 1.0:
            hab += -prob*log2(prob)

    for prob in marg:
        if 0.0 < prob < 1.0:
            hb += -prob*log2(prob)

    return hab - hb

def HAgB(sys, etaed, pn):

    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [a0, a1, b0, b1, c0, c1, d0, d1] = sys[:]
    W4 = 1/sqrt(4)*(qtp.ket('0001') + qtp.ket('0010') + qtp.ket('0100')+qtp.ket('1000'))
    Vac4 = qtp.ket('0000')
    rho = etaed * (W4.proj()) + (1-etaed) * Vac4.proj()

    coh10 = np.exp(-abs(a0)**2/2)*(qtp.ket('0')+a0*qtp.ket('1'))
    coh11 = np.exp(-abs(a1)**2/2)*(qtp.ket('0')+a1*qtp.ket('1'))
    coh20 = np.exp(-abs(b0)**2/2)*(qtp.ket('0')+b0*qtp.ket('1'))
    coh21 = np.exp(-abs(b1)**2/2)*(qtp.ket('0')+b1*qtp.ket('1'))
    coh30 = np.exp(-abs(c0)**2/2)*(qtp.ket('0')+c0*qtp.ket('1'))
    coh31 = np.exp(-abs(c1)**2/2)*(qtp.ket('0')+c1*qtp.ket('1'))
    coh40 = np.exp(-abs(d0)**2/2)*(qtp.ket('0')+d0*qtp.ket('1'))
    coh41 = np.exp(-abs(d1)**2/2)*(qtp.ket('0')+d1*qtp.ket('1'))

    a00 = (1-pDC)*coh10.proj()
    a01 = id - a00
    a10 = (1-pDC)*coh11.proj()
    a11 = id - a10
    b00 = (1-pDC)*coh20.proj()
    b01 = id - b00
    b10 = (1-pDC)*coh21.proj()
    b11 = id - b10
    c00 = (1-pDC)*coh30.proj()
    c01 = id - c00
    c10 = (1-pDC)*coh31.proj()
    c11 = id - c10
    d00 = (1-pDC)*coh40.proj()
    d01 = id - d00
    d10 = (1-pDC)*coh41.proj()
    d11 = id - d10

    p00 = (rho*qtp.tensor(a00, a00, id, id)).tr().real
    p01 = (rho*qtp.tensor(a00, a01, id, id)).tr().real
    p10 = (rho*qtp.tensor(a01, a00, id, id)).tr().real
    p11 = (rho*qtp.tensor(a01, a01, id, id)).tr().real

    pp00 = (1-pn) * p00 + pn * p10
    pp01 = (1-pn) * p01 + pn * p11
    pp10 = (1-pn) * p10 + pn * p00
    pp11 = (1-pn) * p11 + pn * p01

    pb0 = (rho*qtp.tensor(id, a00, id, id)).tr().real
    pb1 = (rho*qtp.tensor(id, a01, id, id)).tr().real
    qjoint = [pp00, pp01, pp10, pp11]
    qmarg = [pb0, pb1]

    return cond_ent(qjoint, qmarg)

def objective(ti, pn):

    obj = 0.0
    F = [A[0][0], 1 - A[0][0]]             
    for a in range(A_config[0]):
        b = (a + 1) % 2                
        M = (1-pn) * F[a] + pn * F[b]    
        obj += M * (Z[a] + Dagger(Z[a]) + (1-ti)*Dagger(Z[a])*Z[a]) + ti*Z[a]*Dagger(Z[a])

    return obj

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

def score_constraints(sys, etaed):

    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [a0, a1, b0, b1, c0, c1, d0, d1] = sys[:]
    W4 = 1/sqrt(4)*(qtp.ket('0001') + qtp.ket('0010') + qtp.ket('0100')+qtp.ket('1000'))
    Vac4 = qtp.ket('0000')
    rho = etaed * (W4.proj()) + (1-etaed) * Vac4.proj()

    coh10 = np.exp(-abs(a0)**2/2)*(qtp.ket('0')+a0*qtp.ket('1'))
    coh11 = np.exp(-abs(a1)**2/2)*(qtp.ket('0')+a1*qtp.ket('1'))
    coh20 = np.exp(-abs(b0)**2/2)*(qtp.ket('0')+b0*qtp.ket('1'))
    coh21 = np.exp(-abs(b1)**2/2)*(qtp.ket('0')+b1*qtp.ket('1'))
    coh30 = np.exp(-abs(c0)**2/2)*(qtp.ket('0')+c0*qtp.ket('1'))
    coh31 = np.exp(-abs(c1)**2/2)*(qtp.ket('0')+c1*qtp.ket('1'))
    coh40 = np.exp(-abs(d0)**2/2)*(qtp.ket('0')+d0*qtp.ket('1'))
    coh41 = np.exp(-abs(d1)**2/2)*(qtp.ket('0')+d1*qtp.ket('1'))

    a00 = (1-pDC)*coh10.proj()
    a01 = id - a00
    a10 = (1-pDC)*coh11.proj()
    a11 = id - a10
    b00 = (1-pDC)*coh20.proj()
    b01 = id - b00
    b10 = (1-pDC)*coh21.proj()
    b11 = id - b10
    c00 = (1-pDC)*coh30.proj()
    c01 = id - c00
    c10 = (1-pDC)*coh31.proj()
    c11 = id - c10
    d00 = (1-pDC)*coh40.proj()
    d01 = id - d00
    d10 = (1-pDC)*coh41.proj()
    d11 = id - d10


    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]
    D_meas = [[d00, d01], [d10, d11]]

    constraints = []
    for x in range(2):
        for y in range(2):
            for z in range(2):
                for w in range(2):
                    constraints += [A[x][0]*B[y][0]*C[z][0]*D[w][0] - (rho*qtp.tensor(A_meas[x][0], B_meas[y][0], C_meas[z][0], D_meas[w][0])).tr().real]

    for x in range(2):
        for y in range(2):
            for z in range(2):
                constraints += [A[x][0]*B[y][0]*C[z][0] - (rho*qtp.tensor(A_meas[x][0], B_meas[y][0], C_meas[z][0], id)).tr().real]
    for x in range(2):
        for y in range(2):
            for w in range(2):
                constraints += [A[x][0]*B[y][0]*D[w][0] - (rho*qtp.tensor(A_meas[x][0], B_meas[y][0], id, D_meas[w][0])).tr().real]
    for x in range(2):
        for z in range(2):
            for w in range(2):
                constraints += [A[x][0]*C[z][0]*D[w][0] - (rho*qtp.tensor(A_meas[x][0], id, C_meas[z][0], D_meas[w][0])).tr().real]
    for y in range(2):
        for z in range(2):
            for w in range(2):
                constraints += [B[y][0]*C[z][0]*D[w][0] - (rho*qtp.tensor(id, B_meas[y][0], C_meas[z][0], D_meas[w][0])).tr().real]

    for x in range(2):
        for y in range(2):
              constraints += [A[x][0]*B[y][0] - (rho*qtp.tensor(A_meas[x][0], B_meas[y][0], id, id)).tr().real]                
    for x in range(2):
        for z in range(2):
              constraints += [A[x][0]*C[z][0] - (rho*qtp.tensor(A_meas[x][0], id, C_meas[z][0], id)).tr().real]  
    for x in range(2):
        for w in range(2):
              constraints += [A[x][0]*D[w][0] - (rho*qtp.tensor(A_meas[x][0], id, id, D_meas[w][0])).tr().real]  
    for y in range(2):
        for z in range(2):
              constraints += [B[y][0]*C[z][0] - (rho*qtp.tensor(id, B_meas[y][0], C_meas[z][0], id)).tr().real]  
    for y in range(2):
        for w in range(2):
              constraints += [B[y][0]*D[w][0] - (rho*qtp.tensor(id, B_meas[y][0], id, D_meas[w][0])).tr().real]  
    for z in range(2):
        for w in range(2):
              constraints += [C[z][0]*D[w][0] - (rho*qtp.tensor(id, id, C_meas[z][0], D_meas[w][0])).tr().real]  


    constraints += [A[0][0] - (rho*qtp.tensor(A_meas[0][0], id, id, id)).tr().real]
    constraints += [B[0][0] - (rho*qtp.tensor(id, B_meas[0][0], id, id)).tr().real]
    constraints += [C[0][0] - (rho*qtp.tensor(id, id, C_meas[0][0], id)).tr().real]
    constraints += [D[0][0] - (rho*qtp.tensor(id, id, id, D_meas[0][0])).tr().real]
    constraints += [A[1][0] - (rho*qtp.tensor(A_meas[1][0], id, id, id)).tr().real]
    constraints += [B[1][0] - (rho*qtp.tensor(id, B_meas[1][0], id, id)).tr().real]
    constraints += [C[1][0] - (rho*qtp.tensor(id, id, C_meas[1][0], id)).tr().real]
    constraints += [D[1][0] - (rho*qtp.tensor(id, id, id, D_meas[1][0])).tr().real]

    return constraints[:]

def sys2vec(sys, etaed):

    [id, sx, sy, sz] = [qtp.qeye(2), qtp.sigmax(), qtp.sigmay(), qtp.sigmaz()]
    [a0, a1, b0, b1, c0, c1, d0, d1] = sys[:]
    W4 = 1/sqrt(4)*(qtp.ket('0001') + qtp.ket('0010') + qtp.ket('0100')+qtp.ket('1000'))
    Vac4 = qtp.ket('0000')
    rho = etaed * (W4.proj()) + (1-etaed) * Vac4.proj()

    coh10 = np.exp(-abs(a0)**2/2)*(qtp.ket('0')+a0*qtp.ket('1'))
    coh11 = np.exp(-abs(a1)**2/2)*(qtp.ket('0')+a1*qtp.ket('1'))
    coh20 = np.exp(-abs(b0)**2/2)*(qtp.ket('0')+b0*qtp.ket('1'))
    coh21 = np.exp(-abs(b1)**2/2)*(qtp.ket('0')+b1*qtp.ket('1'))
    coh30 = np.exp(-abs(c0)**2/2)*(qtp.ket('0')+c0*qtp.ket('1'))
    coh31 = np.exp(-abs(c1)**2/2)*(qtp.ket('0')+c1*qtp.ket('1'))
    coh40 = np.exp(-abs(d0)**2/2)*(qtp.ket('0')+d0*qtp.ket('1'))
    coh41 = np.exp(-abs(d1)**2/2)*(qtp.ket('0')+d1*qtp.ket('1'))

    a00 = (1-pDC)*coh10.proj()
    a01 = id - a00
    a10 = (1-pDC)*coh11.proj()
    a11 = id - a10
    b00 = (1-pDC)*coh20.proj()
    b01 = id - b00
    b10 = (1-pDC)*coh21.proj()
    b11 = id - b10
    c00 = (1-pDC)*coh30.proj()
    c01 = id - c00
    c10 = (1-pDC)*coh31.proj()
    c11 = id - c10
    d00 = (1-pDC)*coh40.proj()
    d01 = id - d00
    d10 = (1-pDC)*coh41.proj()
    d11 = id - d10


    A_meas = [[a00, a01], [a10, a11]]
    B_meas = [[b00, b01], [b10, b11]]
    C_meas = [[c00, c01], [c10, c11]]
    D_meas = [[d00, d01], [d10, d11]]

    vec = []
    for x in range(2):
        for y in range(2):
            for z in range(2):
                for w in range(2):
                    vec += [(rho*qtp.tensor(A_meas[x][0], B_meas[y][0], C_meas[z][0], D_meas[w][0])).tr().real]

    for x in range(2):
        for y in range(2):
            for z in range(2):
                vec += [(rho*qtp.tensor(A_meas[x][0], B_meas[y][0], C_meas[z][0], id)).tr().real]
    for x in range(2):
        for y in range(2):
            for w in range(2):
                vec += [(rho*qtp.tensor(A_meas[x][0], B_meas[y][0], id, D_meas[w][0])).tr().real]
    for x in range(2):
        for z in range(2):
            for w in range(2):
                vec += [(rho*qtp.tensor(A_meas[x][0], id, C_meas[z][0], D_meas[w][0])).tr().real]
    for y in range(2):
        for z in range(2):
            for w in range(2):
                vec += [(rho*qtp.tensor(id, B_meas[y][0], C_meas[z][0], D_meas[w][0])).tr().real]

    for x in range(2):
        for y in range(2):
              vec += [(rho*qtp.tensor(A_meas[x][0], B_meas[y][0], id, id)).tr().real]                
    for x in range(2):
        for z in range(2):
              vec += [(rho*qtp.tensor(A_meas[x][0], id, C_meas[z][0], id)).tr().real]  
    for x in range(2):
        for w in range(2):
              vec += [(rho*qtp.tensor(A_meas[x][0], id, id, D_meas[w][0])).tr().real]  
    for y in range(2):
        for z in range(2):
              vec += [(rho*qtp.tensor(id, B_meas[y][0], C_meas[z][0], id)).tr().real]  
    for y in range(2):
        for w in range(2):
              vec += [(rho*qtp.tensor(id, B_meas[y][0], id, D_meas[w][0])).tr().real]  
    for z in range(2):
        for w in range(2):
              vec += [(rho*qtp.tensor(id, id, C_meas[z][0], D_meas[w][0])).tr().real] 

    vec += [(rho*qtp.tensor(A_meas[0][0], id, id, id)).tr().real]
    vec += [(rho*qtp.tensor(id, B_meas[0][0], id, id)).tr().real]
    vec += [(rho*qtp.tensor(id, id, C_meas[0][0], id)).tr().real]
    vec += [(rho*qtp.tensor(id, id, id, D_meas[0][0])).tr().real]
    vec += [(rho*qtp.tensor(A_meas[1][0], id, id, id)).tr().real]
    vec += [(rho*qtp.tensor(id, B_meas[1][0], id, id)).tr().real]
    vec += [(rho*qtp.tensor(id, id, C_meas[1][0], id)).tr().real]
    vec += [(rho*qtp.tensor(id, id, id, D_meas[1][0])).tr().real]

    return vec[:]

def sdp_dual_vec(SDP):

    raw_vec = SDP.y_mat[-160:]
    vec = [raw_vec[2*k][0][0] - raw_vec[2*k + 1][0][0] for k in range(80)]
    return np.array(vec[:])

def compute_rate(SDP, sys, etaed, pn):

    score_cons = score_constraints(sys[:], etaed)
    SDP.process_constraints(equalities = op_eqs,
                        inequalities = op_ineqs,
                        momentequalities = moment_eqs[:] + score_cons[:],
                        momentinequalities = moment_ineqs)
    ent = compute_entropy(SDP, pn)
    err = HAgB(sys, etaed, pn)
    return ent - err


def compute_dual_vector(SDP, pn):

    dual_vec = np.zeros(80)  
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
            dual_vec = np.zeros(80)
            break

    return dual_vec, ent

def optimise_sys(SDP, sys, etaed, pn):

    NEEDS_IMPROVING = True          
    FIRST_PASS = True               
    improved_sys = sys[:]           
    best_sys = sys[:]          
    dual_vec = np.zeros(80)       

    while(NEEDS_IMPROVING):
        if not FIRST_PASS:
            def f0(x):
                p = sys2vec(x, etaed)
                return -np.dot(p, dual_vec) + HAgB(x, etaed, pn)

            bounds = [[-5, 5]] + [[-5,5] for _ in range(len(sys) - 1)]
            res = minimize(f0, improved_sys[:], bounds = bounds)
            improved_sys = res.x.tolist()[:]   

        score_cons = score_constraints(improved_sys[:], etaed)
        SDP.process_constraints(equalities = op_eqs,
                            inequalities = op_ineqs,
                            momentequalities = moment_eqs[:] + score_cons[:],
                            momentinequalities = moment_ineqs)

        dual_vec, new_ent = compute_dual_vector(SDP, pn)
        new_rate = new_ent - HAgB(improved_sys[:], etaed, pn)

        if not FIRST_PASS:
            if new_rate < best_rate + best_rate*EPS_M or new_rate < best_rate + EPS_A :
                NEEDS_IMPROVING = False
        else:
            starting_rate = new_rate
            best_rate = new_rate
            FIRST_PASS = False

        if new_rate > best_rate:
            print('Optimizing sys (etaed, pn) =', (etaed, pn), ' ... ', starting_rate, '->', new_rate)
            best_rate = new_rate
            best_sys = improved_sys[:]


    return best_rate, best_sys[:]

def optimise_pn(SDP, sys, etaed, pn):

    pn_eps = 0.01   
    pn_eps_min = 0.005

    opt_pn = pn
    rate = compute_rate(SDP, sys, etaed, pn)
    starting_rate = rate

    if pn - pn_eps < 0:
        LEFT = 0
    else:
        new_rate = compute_rate(SDP, sys, etaed, opt_pn - pn_eps)
        if new_rate > rate:
            opt_pn = opt_pn - pn_eps
            rate = new_rate
            print('Optimizing pn (etaed, pn) =', (etaed, opt_pn), ' ... ', starting_rate, '->', rate)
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

        new_rate = compute_rate(SDP, sys, etaed, new_pn)

        if new_rate > rate:
            opt_pn = new_pn
            rate = new_rate
            print('Optimizing pn (etaed, pn) =', (etaed, opt_pn), ' ... ', starting_rate, '->', rate)
        else:
            pn_eps = pn_eps / 2
            if pn_eps < pn_eps_min:
                STILL_OPTIMIZING = 0

    return rate, opt_pn

def optimise_rate(SDP, sys, etaed, pn):

    STILL_OPTIMIZING = 1

    best_rate = compute_rate(SDP, sys, etaed, pn)
    best_sys = sys[:]
    best_pn = pn

    while STILL_OPTIMIZING:
        _, new_sys = optimise_sys(SDP, best_sys[:], etaed, best_pn)
        new_rate, new_pn = optimise_pn(SDP, new_sys[:], etaed, best_pn)


        if (new_rate < best_rate + best_rate*EPS_M) or (new_rate < best_rate + EPS_A):
            STILL_OPTIMIZING = 0

        if new_rate > best_rate:
            best_rate = new_rate
            best_sys = new_sys[:]
            best_pn = new_pn

    return best_rate, best_sys, best_pn

def get_subs():

    subs = {}
    subs.update(ncp.projective_measurement_constraints(A,B,C,D))

    for a in ncp.flatten([A,B,C,D]):
        for z in Z:
            subs.update({z*a : a*z, Dagger(z)*a : a*Dagger(z)})

    return subs

def get_extra_monomials_fast():
    monos = []
    Aflat = ncp.flatten(A)
    Bflat = ncp.flatten(B)
    Cflat = ncp.flatten(C)
    Dflat = ncp.flatten(D)
    ABCD = [z for z in get_monomials(Aflat+Bflat+Cflat+Dflat, 4) if ncdegree(z)>=4]

    return monos[:] + ABCD[:]

def generate_quadrature(m):

    t, w = chaospy.quadrature.radau(m, chaospy.Uniform(0, 1), 1)
    t = t[0]
    return t, w

# %%

LEVEL = 2                 
M = 4                      
T, W = generate_quadrature(M) 
KEEP_M = 0                    
VERBOSE = 1                    
EPS_M, EPS_A = 1e-4, 1e-4        
NUM_SUBWORKERS = 4             


A_config = [2,2]
B_config = [2,2]
C_config = [2,2]
D_config = [2,2]

A = [Ai for Ai in ncp.generate_measurements(A_config, 'A')]
B = [Bj for Bj in ncp.generate_measurements(B_config, 'B')]
C = [Ck for Ck in ncp.generate_measurements(C_config, 'C')]
D = [Dl for Dl in ncp.generate_measurements(D_config, 'D')]
Z = ncp.generate_operators('Z', 2, hermitian=0)


substitutions = get_subs()    
moment_ineqs = []              
moment_eqs = []                   
op_eqs = []                       
op_ineqs = []                   
extra_monos = get_extra_monomials_fast() 


test_sys = [3.44063601666249E-02,	-2.76519969405845E-01,	9.63681962802752E-02,	-1.60399343176885E-01,	9.18405332753615E-02,	-1.69013770339146E-01,	9.49463714266245E-02,	-1.63563895793146E-01]
test_eta = 0.9992
# etaed = 1
pDC = 0
test_pn = 0.0
score_cons = score_constraints(test_sys, test_eta)
ops = ncp.flatten([A,B,C,D,Z])      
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
err = HAgB(test_sys, test_eta, test_pn)
g = ent - err

print(ent)
print(err)
print(g)

# opt_rate, opt_sys, opt_pn = optimise_rate(sdp, test_sys[:], test_eta, test_pn)
# print(opt_rate)
# print(opt_sys)


# %%

# test_sys = [0.010539108192271577, -0.18290737975370416, 0.07508281450557829, -0.12510720325424998, 0.06346144591438617, -0.141448654786743, 0.07328720438624482, -0.13246279734132826]
# etas = np.arange(1,0.9994,-0.0001)
# entropy = []
# results = []
# for etaed in etas:
#     sdp.process_constraints(equalities = op_eqs[:],
# 						inequalities = op_ineqs[:],
# 						momentequalities = moment_eqs[:]+ score_constraints(test_sys, etaed),
# 						momentinequalities = moment_ineqs[:] )
#     opt_rate, opt_sys, opt_pn = optimise_rate(sdp, test_sys[:], etaed, test_pn)
#     entropy += [opt_rate]
#     results.append([etaed, opt_rate, *opt_sys, opt_pn])

#     print(etaed, opt_rate)
#     print(etaed, opt_sys)
#     print(etaed, opt_pn)

#     test_sys = opt_sys
#     test_pn = opt_pn

#     if opt_rate < 0:
#         break

# print(entropy)

# np.savetxt(
#     'directW4disnoisy.csv',
#     np.array(results),
#     delimiter=',',
#     header='etaed,opt_rate,a0,a1,b0,b1,c0,c1,d0,d1,opt_pn',
#     comments=''
# )