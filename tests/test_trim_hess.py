import pytest
import cvxpy as cp
import numpy as np
import glob
import os
import importlib
import itertools
import utils_test
import sys
sys.path.append('../')
from cvxpygen import cpg


# define dimensions and constants shared by both problems
N, nx, nu = 2, 2, 2
L = 2.5e-3
q_weight = 1
r_weight = 1e-3


def condensed_matrices(b):

    # state space matrices
    A = np.eye(nx)
    B = b * np.eye(nx, nu)

    # weights
    Q = q_weight * np.eye(nx * N)
    R = r_weight * np.eye(nu * N)

    # condensed formulation: x = S x_0 + T u
    S = np.vstack([np.linalg.matrix_power(A, i + 1) for i in range(N)])
    T = np.block([[np.linalg.matrix_power(A, i - j) @ B if i >= j else np.zeros((nx, nu))
                   for j in range(N)] for i in range(N)])

    return S, T, Q, R


def trim_hess_v1_problem():
    '''
        min z.T @ [T.T @ Q @ T + R / Ts**2] @ z + 2 * e.T @ Q @ T @ z
        where e = S @ x_0 - x_ref

        The sampling time is a parameter. The change of variable z = u * Ts
        keeps the problem DPP.
    '''

    S, T, Q, R = condensed_matrices(-1 / L)

    # define variables
    z = cp.Variable(nu * N, name='control_action')

    # define parameters
    x_0 = cp.Parameter(nx, name='initial_state')
    x_ref = cp.Parameter(nx * N, name='reference_state')
    Ts = cp.Parameter(1, nonneg = True, name='sample_time')
    inv_Ts_squared = cp.Parameter(1, nonneg=True, name='inv_Ts_squared')

    # define objective
    H1 = 2 * T.T @ Q @ T
    q = 2 * (S @ x_0 - x_ref).T @ (Q @ T)
    objective = cp.Minimize(0.5 * cp.quad_form(z, H1)
                            + 0.5 * inv_Ts_squared * cp.quad_form(z, 2 * R)
                            + q @ z)

    # define constraints
    u_lim = N * np.ones(nu * N)
    constraints = [-u_lim * Ts <= z, z <= u_lim * Ts]

    # define problem
    return cp.Problem(objective, constraints)


def trim_hess_v2_problem():
    '''
        min 0.5 * u.T @ H @ u + q.T @ u

        The Hessian H is a PSD parameter.
    '''

    Ts = 1e-3
    S, T, Q, _ = condensed_matrices(-Ts / L)

    # define variables
    u = cp.Variable(nu * N, name='control_action')

    # define parameters
    x_0 = cp.Parameter(nx, name='initial_state')
    x_ref = cp.Parameter(nx * N, name='reference_state')
    H = cp.Parameter((nu * N, nu * N), PSD=True, name='H_matrix')

    # define objective
    q = 2 * (S @ x_0 - x_ref).T @ (Q @ T)
    objective = cp.Minimize(0.5 * cp.quad_form(u, H) + q @ u)

    # define constraints
    u_lim = N * np.ones(nu * N)
    constraints = [-u_lim <= u, u <= u_lim]

    # define problem
    return cp.Problem(objective, constraints)


def assign_data(prob, name, seed):

    np.random.seed(seed)

    prob.param_dict['initial_state'].value = np.random.randint(1, high=10) * np.random.rand(nx)
    prob.param_dict['reference_state'].value = np.random.randint(1, high=10) * np.random.rand(nx * N)

    if name == 'trim_hess_v1':

        Ts = 1e-3
        prob.param_dict['sample_time'].value = np.array([Ts])
        prob.param_dict['inv_Ts_squared'].value = np.array([1 / Ts ** 2])

    elif name == 'trim_hess_v2':

        _, T, Q, R = condensed_matrices(-1e-3 / L)
        prob.param_dict['H_matrix'].value = 2 * (T.T @ Q @ T + R)

    return prob


def get_primal_vec(prob, name):
    return np.array(prob.var_dict['control_action'].value)

solver_settings = {
    'OSQP': {},
    'SCS': {'eps_abs': 1e-9, 'eps_rel': 1e-9, 'max_iters': 20000},
    'CLARABEL': {'tol_gap_abs': 1e-9, 'tol_gap_rel': 1e-9, 'max_iter': 20000},
    'QOCO': {'abstol': 1e-9, 'reltol': 1e-9, 'max_iters': 20000},
    'QOCOGEN': {'abstol': 1e-9, 'reltol': 1e-9, 'max_iters': 20000},
}

N_RAND = 2

name_solver_seed = [['trim_hess_v1', 'trim_hess_v2'],
                    ['OSQP', 'SCS', 'CLARABEL', 'QOCO', 'QOCOGEN'],
                    list(range(N_RAND))]

name_to_prob = {'trim_hess_v1': trim_hess_v1_problem(),
                'trim_hess_v2': trim_hess_v2_problem()}

test_cases = list(itertools.product(*name_solver_seed))
              

@pytest.mark.parametrize('name, solver, seed', test_cases)
def test(name, solver, seed):

    prob = name_to_prob[name]
    identifier = f'test_{name}_{solver}_{seed}'

    prob = assign_data(prob, name, seed)
    cpg.generate_code(prob, code_dir = identifier, prefix = identifier, solver = solver)
    assert len(glob.glob(os.path.join(identifier, 'cpg_module.*'))) > 0

    module = importlib.import_module(f'{identifier}.cpg_solver')
    prob.register_solve('CPG', module.cpg_solve)

    prob = assign_data(prob, name, seed)
    settings = solver_settings.get(solver)
    assert (settings is not None)

    val_py, prim_py, dual_py, val_cg, prim_cg, dual_cg, prim_py_norm, dual_py_norm, stats_py, stats_cg, sol_cg = \
        utils_test.check(prob, solver, name, get_primal_vec, **settings)

    if not np.isinf(val_py):
        assert abs((val_cg - val_py) / val_py) < 0.1

    if prim_py_norm > 1e-6:
        assert np.linalg.norm(prim_cg - prim_py, 2) / prim_py_norm < 0.1
    else:
        assert np.linalg.norm(prim_cg, 2) < 1e-3

    dual_py_norm = np.linalg.norm(dual_py, 2)
    if dual_py_norm > 1e-6:
        assert np.linalg.norm(dual_cg - dual_py, 2) / dual_py_norm < 0.1
    else:
        assert np.linalg.norm(dual_cg, 2) < 1e-3

    # QOCOGEN is not in CVXPY, but QOCO is an identical (but non-customized) solver, so to check QOCOGEN, we use QOCO.
    if solver == 'QOCOGEN':
        assert stats_cg.solver_name == 'QOCOGEN'
    else:
        assert stats_py.solver_name == stats_cg.solver_name
    assert sol_cg.opt_val == val_cg

