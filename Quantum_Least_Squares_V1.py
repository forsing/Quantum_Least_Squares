# Quantum_Least_Squares 



# ================================================================
# Quantum_Least_Squares_V1.py
# ================================================================
#
# Quantum Least Squares
# Variational Quantum Circuit
# Complex Amplitude Regression
# Quantum Parameter Shift
# Exact First and Second Inclusion Moments
# Coherent Seven-Body Interference
# Exact Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# ================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import random
import math

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector


# ================================================================
# REPRODUCIBILITY
# ================================================================

random.seed(39)
np.random.seed(39)


# ================================================================
# CSV
# ================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ================================================================
# CONFIGURATION
# ================================================================

N = 39
K = 7

PAIR_COUNT = math.comb(K, 2)

TOTAL_COMBINATIONS = math.comb(N, K)

MAX_RUN = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

QUBITS = 2
PARAMETER_COUNT = 6

BATCH_SIZE = 192

MAP_LEFT_SIZE = 19
MAP_BLOCK_SIZE = 96

AMPLITUDE_LIMIT = 0.94

EPS = 1.0e-14

DETAILS = False
RUN_INTERNAL_CHECKS = True

SEPARATOR = "=" * 66

PAIR_I, PAIR_J = np.triu_indices(N, 1)

INITIAL_ANGLES = np.array(
    [
        0.31,
        -0.47,
        0.63,
        0.29,
        -0.38,
        0.52
    ],
    dtype=np.float64
)


# ================================================================
# MODEL PARAMETERS
# ================================================================

@dataclass(frozen=True)
class Settings:

    short_memory: float
    long_memory: float
    pair_weight: float
    max_iterations: int


SETTINGS = (
    Settings(
        short_memory=0.35,
        long_memory=0.93,
        pair_weight=0.50,
        max_iterations=12
    ),
    Settings(
        short_memory=0.65,
        long_memory=0.975,
        pair_weight=1.00,
        max_iterations=16
    ),
    Settings(
        short_memory=0.82,
        long_memory=0.992,
        pair_weight=1.50,
        max_iterations=20
    ),
)


@dataclass
class Result:

    path: Path
    validation_nll: float
    test_nll: float
    validation_ls: float
    test_ls: float
    settings: Settings
    angles: np.ndarray
    amplitudes: np.ndarray
    next_numbers: tuple
    next_log_probability: float


# ================================================================
# BASIC UTILITIES
# ================================================================

def require(condition, message):

    if not bool(condition):
        raise RuntimeError(message)


def check_finite(values, name):

    require(
        np.all(np.isfinite(values)),
        f"Neispravne numericke vrednosti: {name}"
    )


def format_numbers(numbers):

    return " ".join(
        f"{int(number):02d}"
        for number in numbers
    )


def longest_run(numbers):

    previous = None

    current = 0
    maximum = 0

    for number in numbers:

        if (
            previous is not None
            and number == previous + 1
        ):

            current += 1

        else:

            current = 1

        maximum = max(
            maximum,
            current
        )

        previous = number

    return maximum


def validate_next(numbers):

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        tuple(sorted(numbers)) == tuple(numbers),
        "NEXT nije sortiran."
    )

    require(
        min(numbers) >= 1 and max(numbers) <= N,
        "NEXT je van dozvoljenog opsega."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT ima vise od cetiri uzastopna broja."
    )


# ================================================================
# CSV INPUT
# ================================================================

def read_csv(path):

    require(
        path.is_file(),
        f"CSV nije pronadjen: {path}"
    )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as source:

        for line_number, line in enumerate(source, start=1):

            line = line.strip()

            if not line:
                continue

            line = line.replace(",", " ")
            line = line.replace(";", " ")
            line = line.replace("|", " ")
            line = line.replace("\t", " ")

            fields = line.split()

            require(
                len(fields) == K,
                (
                    f"{path.name}, red {line_number}: "
                    f"ocekujem {K} brojeva."
                )
            )

            try:

                numbers = tuple(
                    int(value)
                    for value in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan broj."
                ) from error

            require(
                len(set(numbers)) == K,
                f"{path.name}, red {line_number}: duplikati."
            )

            require(
                min(numbers) >= 1 and max(numbers) <= N,
                f"{path.name}, red {line_number}: opseg."
            )

            rows.append(
                tuple(sorted(numbers))
            )

    require(
        len(rows) >= 100,
        "Nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int64
    )


def occupancy_history(draws):

    history = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    history[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1.0

    require(
        np.all(history.sum(axis=1) == K),
        "Neispravna istorijska reprezentacija."
    )

    return history


# ================================================================
# CAUSAL QUANTUM INPUT
# ================================================================
#
# Four amplitude coordinates per number.
#
# 1. Current occupation.
# 2. Short temporal memory.
# 3. Long temporal memory.
# 4. Recurrence displacement.
#
# All coordinates are computed chronologically.
#
# Each input is centered across the 39 sites.
# No future information enters the representation.
# ================================================================

def construct_inputs(history, settings):

    size = len(history)

    inputs = np.empty(
        (size, N, 4),
        dtype=np.float64
    )

    short = np.zeros(
        N,
        dtype=np.float64
    )

    long = np.zeros(
        N,
        dtype=np.float64
    )

    age = np.zeros(
        N,
        dtype=np.float64
    )

    last_age = np.zeros(
        N,
        dtype=np.float64
    )

    for t in range(size):

        current = history[t]

        short = (
            settings.short_memory * short
            + (1.0 - settings.short_memory)
            * current
        )

        long = (
            settings.long_memory * long
            + (1.0 - settings.long_memory)
            * current
        )

        age += 1.0

        observed = current > 0.5

        last_age[observed] = age[observed]

        age[observed] = 0.0

        recurrence = np.tanh(
            (
                np.log1p(age)
                - np.log1p(last_age)
            ) / 2.0
        )

        raw = np.column_stack(
            (
                current,
                short,
                long,
                recurrence
            )
        )

        raw -= raw.mean(
            axis=0,
            keepdims=True
        )

        column_norm = np.sqrt(
            np.mean(
                raw * raw,
                axis=0,
                keepdims=True
            )
        )

        raw /= np.maximum(
            column_norm,
            0.10
        )

        # One common scale for all sites.
        # This preserves the zero-sum constraint.

        largest_norm = np.max(
            np.linalg.norm(
                raw,
                axis=1
            )
        )

        scale = (
            AMPLITUDE_LIMIT
            / (
                K
                * max(largest_norm, EPS)
            )
        )

        inputs[t] = (
            scale * raw
        )

    check_finite(
        inputs,
        "kvantni ulazi"
    )

    require(
        np.max(
            np.abs(
                inputs.sum(axis=1)
            )
        ) < 1.0e-10,
        "Kvantni ulazi nisu centrirani."
    )

    require(
        np.max(
            np.linalg.norm(
                inputs,
                axis=2
            )
        ) <= AMPLITUDE_LIMIT / K + 1.0e-12,
        "Prekoracena granica amplituda."
    )

    return inputs


# ================================================================
# PARAMETRIC QISKIT CIRCUIT
# ================================================================
#
# Every parameter occurs in exactly one Pauli rotation.
#
# This permits an exact amplitude parameter-shift derivative.
# ================================================================

def quantum_circuit(angles):

    angles = np.asarray(
        angles,
        dtype=np.float64
    )

    require(
        angles.shape == (PARAMETER_COUNT,),
        "Pogresan broj kvantnih uglova."
    )

    circuit = QuantumCircuit(
        QUBITS,
        name="QuantumLeastSquares"
    )

    circuit.ry(
        float(angles[0]),
        0
    )

    circuit.rx(
        float(angles[1]),
        1
    )

    circuit.cx(
        0,
        1
    )

    circuit.rz(
        float(angles[2]),
        0
    )

    circuit.ry(
        float(angles[3]),
        1
    )

    circuit.rxx(
        float(angles[4]),
        0,
        1
    )

    circuit.rz(
        0.37,
        1
    )

    circuit.cx(
        1,
        0
    )

    circuit.ry(
        float(angles[5]),
        0
    )

    circuit.rx(
        -0.41,
        1
    )

    return circuit


def quantum_operator(angles):

    circuit = quantum_circuit(
        angles
    )

    matrix = Operator(
        circuit
    ).data

    return np.asarray(
        matrix,
        dtype=np.complex128
    )


def amplitude_channel(angles):

    # Qiskit computes the exact complex transition operator.
    #
    # The selected physical transition amplitude is:
    #
    # <00| U(theta) |input>

    operator = quantum_operator(
        angles
    )

    return operator[0, :].copy()


def amplitude_parameter_shift(angles):

    # Exact derivative of a complex amplitude.
    #
    # dU/dtheta =
    # [U(theta + pi/2) - U(theta - pi/2)]
    # / (2 * sqrt(2))
    #
    # This differs from the usual probability shift factor.

    derivatives = np.empty(
        (PARAMETER_COUNT, 4),
        dtype=np.complex128
    )

    for index in range(PARAMETER_COUNT):

        plus = angles.copy()
        minus = angles.copy()

        plus[index] += np.pi / 2.0

        minus[index] -= np.pi / 2.0

        derivatives[index] = (
            amplitude_channel(plus)
            - amplitude_channel(minus)
        ) / (2.0 * np.sqrt(2.0))

    return derivatives


def quantum_amplitudes(inputs, channel):

    # Batched contraction of Qiskit's simulated unitary
    # with the real amplitude inputs.
    #
    # The channel is not a classical trained regression layer.

    amplitudes = np.einsum(
        "...d,d->...",
        inputs,
        channel,
        optimize=False
    )

    check_finite(
        amplitudes,
        "Qiskit amplitude"
    )

    return amplitudes


# ================================================================
# COHERENT JOINT DISTRIBUTION
# ================================================================
#
# S is a subset containing exactly K numbers.
#
# A(S) = 1 + sum of z_i for i in S
#
# mass(S) = |A(S)|^2
#
# The reference amplitude 1 defines coherent interference.
#
# Since sum(z_i) = 0:
#
# Z = C(N,K) * (1 + b0 * sum |z_i|^2)
#
# b0 = K*(N-K)/(N*(N-1))
#
# The amplitude bound guarantees strictly positive mass.
# ================================================================

def zero_order_coefficient(n, k):

    return (
        k * (n - k)
        / (n * (n - 1))
    )


def moment_coefficients(n, k, order):

    remaining = n - order

    selected = k - order

    require(
        remaining > 1,
        "Nedovoljno preostalih elemenata."
    )

    require(
        selected >= 0,
        "Neispravan red momenta."
    )

    a = (
        1.0
        - selected / remaining
    )

    b = (
        selected
        * (remaining - selected)
        / (
            remaining
            * (remaining - 1)
        )
    )

    c = (
        a * a
        - b / remaining
    )

    inclusion = 1.0

    for index in range(order):

        inclusion *= (
            (k - index)
            / (n - index)
        )

    return a, b, c, inclusion


def partition_denominator(z):

    n = z.shape[-1]

    energy = np.sum(
        np.abs(z) ** 2,
        axis=-1
    )

    b0 = zero_order_coefficient(
        n,
        K
    )

    return (
        1.0 + b0 * energy
    )


def exact_log_partition(z, k=K):

    z = np.asarray(
        z,
        dtype=np.complex128
    )

    n = z.shape[-1]

    energy = np.sum(
        np.abs(z) ** 2,
        axis=-1
    )

    b0 = zero_order_coefficient(
        n,
        k
    )

    return (
        math.log(math.comb(n, k))
        + np.log1p(b0 * energy)
    )


def configuration_mass(z, numbers):

    indices = np.asarray(
        numbers,
        dtype=np.int64
    ) - 1

    amplitude = (
        1.0 + np.sum(z[indices])
    )

    return float(
        np.abs(amplitude) ** 2
    )


# ================================================================
# EXACT SINGLE AND PAIR MOMENTS
# ================================================================
#
# For a fixed subset R:
#
# s = sum(z_i), i in R
# q = sum(|z_i|^2), i in R
# Q = sum(|z_i|^2)
#
# Conditional expected mass:
#
# E_R = 1 + 2*a*Re(s) + c*|s|^2 + b*(Q-q)
#
# Inclusion probability:
#
# P(R subset S) = inclusion * E_R / denominator
#
# No enumeration is required during training.
# ================================================================

def exact_moments(z, k=K):

    z = np.asarray(
        z,
        dtype=np.complex128
    )

    if z.ndim == 1:

        z = z[None, :]

    batch, n = z.shape

    pair_i, pair_j = np.triu_indices(
        n,
        1
    )

    energy_site = np.abs(z) ** 2

    energy = np.sum(
        energy_site,
        axis=1
    )

    b0 = zero_order_coefficient(
        n,
        k
    )

    denominator = (
        1.0 + b0 * energy
    )

    a1, b1, c1, inclusion1 = moment_coefficients(
        n,
        k,
        1
    )

    singleton_mass = (
        1.0
        + 2.0 * a1 * z.real
        + c1 * energy_site
        + b1 * (
            energy[:, None]
            - energy_site
        )
    )

    singleton_probabilities = (
        inclusion1
        * singleton_mass
        / denominator[:, None]
    )

    a2, b2, c2, inclusion2 = moment_coefficients(
        n,
        k,
        2
    )

    pair_sum = (
        z[:, pair_i]
        + z[:, pair_j]
    )

    pair_energy = (
        energy_site[:, pair_i]
        + energy_site[:, pair_j]
    )

    pair_mass = (
        1.0
        + 2.0 * a2 * pair_sum.real
        + c2 * np.abs(pair_sum) ** 2
        + b2 * (
            energy[:, None]
            - pair_energy
        )
    )

    pair_probabilities = (
        inclusion2
        * pair_mass
        / denominator[:, None]
    )

    return (
        singleton_probabilities,
        pair_probabilities
    )


# ================================================================
# QUANTUM LEAST SQUARES
# ================================================================
#
# L1 = sum_i (p_i - y_i)^2 / K
#
# L2 = sum_ij (p_ij - y_i*y_j)^2 / C(K,2)
#
# Total loss:
#
# L = L1 + lambda * L2
#
# The derivative is obtained from exact moment derivatives
# and quantum amplitude parameter shifts.
# ================================================================

def batch_loss_and_adjoint(
    z,
    targets,
    pair_weight
):

    batch, n = z.shape

    require(
        n == N,
        "Pogresan broj kvantnih amplituda."
    )

    energy_site = np.abs(z) ** 2

    energy = energy_site.sum(
        axis=1
    )

    b0 = zero_order_coefficient(
        N,
        K
    )

    denominator = (
        1.0 + b0 * energy
    )

    a1, b1, c1, inclusion1 = moment_coefficients(
        N,
        K,
        1
    )

    a2, b2, c2, inclusion2 = moment_coefficients(
        N,
        K,
        2
    )

    # ------------------------------------------------------------
    # SINGLETON MOMENTS
    # ------------------------------------------------------------

    moment1 = (
        1.0
        + 2.0 * a1 * z.real
        + c1 * energy_site
        + b1 * (
            energy[:, None]
            - energy_site
        )
    )

    probability1 = (
        inclusion1
        * moment1
        / denominator[:, None]
    )

    residual1 = (
        probability1 - targets
    )

    loss1 = np.sum(
        residual1 ** 2,
        axis=1
    ) / K

    weight1 = (
        2.0
        * residual1
        * inclusion1
        / (
            K
            * denominator[:, None]
        )
    )

    # The complex adjoint g satisfies
    #
    # dL = 2 Re(sum(conjugate(g) * dz))

    adjoint = (
        weight1
        * (
            a1
            + (c1 - b1) * z
        )
        + b1
        * weight1.sum(
            axis=1,
            keepdims=True
        )
        * z
    )

    denominator_adjoint = (
        -2.0
        * np.sum(
            residual1 * probability1,
            axis=1
        )
        / (
            K * denominator
        )
    )

    # ------------------------------------------------------------
    # PAIR MOMENTS
    # ------------------------------------------------------------

    pair_sum = (
        z[:, PAIR_I]
        + z[:, PAIR_J]
    )

    pair_energy = (
        energy_site[:, PAIR_I]
        + energy_site[:, PAIR_J]
    )

    moment2 = (
        1.0
        + 2.0 * a2 * pair_sum.real
        + c2 * np.abs(pair_sum) ** 2
        + b2 * (
            energy[:, None]
            - pair_energy
        )
    )

    probability2 = (
        inclusion2
        * moment2
        / denominator[:, None]
    )

    target_pairs = (
        targets[:, PAIR_I]
        * targets[:, PAIR_J]
    )

    residual2 = (
        probability2 - target_pairs
    )

    loss2 = (
        pair_weight
        * np.sum(
            residual2 ** 2,
            axis=1
        )
        / PAIR_COUNT
    )

    weight2 = (
        2.0
        * pair_weight
        * residual2
        * inclusion2
        / (
            PAIR_COUNT
            * denominator[:, None]
        )
    )

    # Symmetric pair incidence.
    #
    # Each unordered pair is represented twice here solely
    # to accumulate derivatives at both endpoints.

    incidence = np.zeros(
        (batch, N, N),
        dtype=np.float64
    )

    incidence[:, PAIR_I, PAIR_J] = weight2

    incidence[:, PAIR_J, PAIR_I] = weight2

    row_weight = incidence.sum(
        axis=2
    )

    neighbor_sum = np.einsum(
        "bij,bj->bi",
        incidence,
        z,
        optimize=False
    )

    total_pair_weight = weight2.sum(
        axis=1,
        keepdims=True
    )

    adjoint += (
        a2 * row_weight
        + (c2 - b2) * row_weight * z
        + c2 * neighbor_sum
        + b2 * total_pair_weight * z
    )

    denominator_adjoint += (
        -2.0
        * pair_weight
        * np.sum(
            residual2 * probability2,
            axis=1
        )
        / (
            PAIR_COUNT
            * denominator
        )
    )

    adjoint += (
        b0
        * denominator_adjoint[:, None]
        * z
    )

    loss = np.sum(
        loss1 + loss2
    )

    check_finite(
        adjoint,
        "Least Squares adjoint"
    )

    require(
        np.isfinite(loss),
        "Least Squares greska nije konacna."
    )

    return float(loss), adjoint


# ================================================================
# EXACT QUANTUM GRADIENT
# ================================================================

def objective_and_gradient(
    angles,
    inputs,
    targets,
    pair_weight
):

    channel = amplitude_channel(
        angles
    )

    derivatives = amplitude_parameter_shift(
        angles
    )

    total_loss = 0.0

    channel_adjoint = np.zeros(
        4,
        dtype=np.complex128
    )

    size = len(inputs)

    require(
        size == len(targets),
        "Broj ulaza i ciljeva nije jednak."
    )

    require(
        size > 0,
        "Prazan trening."
    )

    for start in range(
        0,
        size,
        BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            size
        )

        x = inputs[start:stop]

        y = targets[start:stop]

        z = quantum_amplitudes(
            x,
            channel
        )

        loss, adjoint = batch_loss_and_adjoint(
            z,
            y,
            pair_weight
        )

        total_loss += loss

        channel_adjoint += np.einsum(
            "bnd,bn->d",
            x,
            adjoint,
            optimize=False
        )

    gradient = (
        2.0
        * np.real(
            derivatives
            @ np.conjugate(channel_adjoint)
        )
        / size
    )

    mean_loss = (
        total_loss / size
    )

    check_finite(
        gradient,
        "Quantum Parameter Shift gradijent"
    )

    return (
        float(mean_loss),
        gradient
    )


# ================================================================
# VARIATIONAL TRAINING
# ================================================================

def fit_quantum_model(
    inputs,
    targets,
    settings,
    initial_angles
):

    initial_angles = np.asarray(
        initial_angles,
        dtype=np.float64
    ).copy()

    initial_loss, _ = objective_and_gradient(
        initial_angles,
        inputs,
        targets,
        settings.pair_weight
    )

    best_loss = initial_loss

    best_angles = initial_angles.copy()

    def objective(angles):

        nonlocal best_loss
        nonlocal best_angles

        loss, gradient = objective_and_gradient(
            angles,
            inputs,
            targets,
            settings.pair_weight
        )

        if loss < best_loss:

            best_loss = loss

            best_angles = angles.copy()

        return loss, gradient

    optimization = minimize(
        objective,
        initial_angles,
        method="BFGS",
        jac=True,
        options={
            "maxiter": settings.max_iterations,
            "gtol": 1.0e-8,
            "disp": False
        }
    )

    if (
        np.isfinite(optimization.fun)
        and optimization.fun < best_loss
    ):

        best_loss = float(
            optimization.fun
        )

        best_angles = np.asarray(
            optimization.x,
            dtype=np.float64
        ).copy()

    require(
        best_loss <= initial_loss + 1.0e-12,
        "Optimizacija je povecala trening gresku."
    )

    check_finite(
        best_angles,
        "nauceni kvantni uglovi"
    )

    if DETAILS:

        print(
            f"TRAIN LS   | {initial_loss:.10f} -> {best_loss:.10f}"
        )

        print(
            f"ITERACIJE  | {optimization.nit}"
        )

        print(
            f"STATUS     | {optimization.message}"
        )

    return best_angles


# ================================================================
# CHRONOLOGICAL EVALUATION
# ================================================================

def evaluate_model(
    inputs,
    targets,
    angles
):

    channel = amplitude_channel(
        angles
    )

    losses = []
    nll_values = []

    for start in range(
        0,
        len(inputs),
        BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            len(inputs)
        )

        x = inputs[start:stop]
        y = targets[start:stop]

        z = quantum_amplitudes(
            x,
            channel
        )

        p1, p2 = exact_moments(
            z
        )

        target_pairs = (
            y[:, PAIR_I]
            * y[:, PAIR_J]
        )

        ls1 = np.sum(
            (p1 - y) ** 2,
            axis=1
        ) / K

        ls2 = np.sum(
            (p2 - target_pairs) ** 2,
            axis=1
        ) / PAIR_COUNT

        losses.extend(
            (ls1 + ls2).tolist()
        )

        observed_amplitudes = (
            1.0
            + np.sum(
                z * y,
                axis=1
            )
        )

        observed_mass = (
            np.abs(observed_amplitudes) ** 2
        )

        require(
            np.all(observed_mass > 0.0),
            "Nulta masa istorijskog ishoda."
        )

        log_z = exact_log_partition(
            z
        )

        nll = (
            log_z
            - np.log(observed_mass)
        )

        check_finite(
            nll,
            "NLL"
        )

        nll_values.extend(
            nll.tolist()
        )

    require(
        len(nll_values) == len(targets),
        "Nedostaju rezultati evaluacije."
    )

    return (
        float(np.mean(losses)),
        float(np.mean(nll_values))
    )


# ================================================================
# EXACT GLOBAL MAP
# ================================================================
#
# Split the 39 sites into two disjoint parts.
#
# S = L union R
#
# A(S) = 1 + A(L) + A(R)
#
# Enumerate every compatible cardinality split.
#
# The complete search covers all C(39,7) combinations before
# the maximum-run constraint.
#
# No random sampling.
# No beam search.
# No ranking of historical frequencies.
# ================================================================

@dataclass
class HalfConfigurations:

    numbers: np.ndarray
    amplitudes: np.ndarray
    prefix_run: np.ndarray
    suffix_run: np.ndarray


def half_configurations(
    z,
    start,
    stop,
    count,
    max_run
):

    if count == 0:

        return HalfConfigurations(
            numbers=np.empty(
                (1, 0),
                dtype=np.int16
            ),
            amplitudes=np.zeros(
                1,
                dtype=np.complex128
            ),
            prefix_run=np.zeros(
                1,
                dtype=np.int16
            ),
            suffix_run=np.zeros(
                1,
                dtype=np.int16
            )
        )

    rows = []

    prefix_values = []
    suffix_values = []

    for chosen in combinations(
        range(start, stop),
        count
    ):

        if longest_run(chosen) > max_run:
            continue

        prefix = 0

        for value in chosen:

            if value == start + prefix:

                prefix += 1

            else:

                break

        suffix = 0

        for value in reversed(chosen):

            if value == stop - 1 - suffix:

                suffix += 1

            else:

                break

        rows.append(chosen)

        prefix_values.append(prefix)

        suffix_values.append(suffix)

    if not rows:

        return HalfConfigurations(
            numbers=np.empty(
                (0, count),
                dtype=np.int16
            ),
            amplitudes=np.empty(
                0,
                dtype=np.complex128
            ),
            prefix_run=np.empty(
                0,
                dtype=np.int16
            ),
            suffix_run=np.empty(
                0,
                dtype=np.int16
            )
        )

    numbers = np.asarray(
        rows,
        dtype=np.int16
    )

    amplitudes = np.sum(
        z[numbers],
        axis=1
    )

    return HalfConfigurations(
        numbers=numbers,
        amplitudes=amplitudes,
        prefix_run=np.asarray(
            prefix_values,
            dtype=np.int16
        ),
        suffix_run=np.asarray(
            suffix_values,
            dtype=np.int16
        )
    )


def exact_global_map(
    z,
    cardinality=K,
    max_run=MAX_RUN,
    split=MAP_LEFT_SIZE
):

    z = np.asarray(
        z,
        dtype=np.complex128
    )

    n = len(z)

    require(
        0 < split < n,
        "Neispravna MAP podela."
    )

    best_mass = -np.inf
    best_numbers = None

    visited = 0

    for left_count in range(cardinality + 1):

        right_count = (
            cardinality - left_count
        )

        if left_count > split:
            continue

        if right_count > n - split:
            continue

        left = half_configurations(
            z,
            0,
            split,
            left_count,
            max_run
        )

        right = half_configurations(
            z,
            split,
            n,
            right_count,
            max_run
        )

        if (
            len(left.amplitudes) == 0
            or len(right.amplitudes) == 0
        ):

            continue

        for start in range(
            0,
            len(left.amplitudes),
            MAP_BLOCK_SIZE
        ):

            stop = min(
                start + MAP_BLOCK_SIZE,
                len(left.amplitudes)
            )

            left_block = (
                1.0
                + left.amplitudes[start:stop]
            )

            # Limit temporary matrices on the M1.

            right_block_size = max(
                1,
                700000 // len(left_block)
            )

            for right_start in range(
                0,
                len(right.amplitudes),
                right_block_size
            ):

                right_stop = min(
                    right_start + right_block_size,
                    len(right.amplitudes)
                )

                right_block = right.amplitudes[
                    right_start:right_stop
                ]

                real = (
                    left_block.real[:, None]
                    + right_block.real[None, :]
                )

                imaginary = (
                    left_block.imag[:, None]
                    + right_block.imag[None, :]
                )

                mass = (
                    real * real
                    + imaginary * imaginary
                )

                compatible = (
                    left.suffix_run[
                        start:stop,
                        None
                    ]
                    + right.prefix_run[
                        None,
                        right_start:right_stop
                    ]
                    <= max_run
                )

                visited += int(
                    np.count_nonzero(compatible)
                )

                mass[~compatible] = -np.inf

                flat_index = int(
                    np.argmax(mass)
                )

                value = float(
                    mass.flat[flat_index]
                )

                if not np.isfinite(value):
                    continue

                if value < best_mass:
                    continue

                local_left, local_right = np.unravel_index(
                    flat_index,
                    mass.shape
                )

                left_index = (
                    start + local_left
                )

                right_index = (
                    right_start + local_right
                )

                candidate = tuple(
                    int(index) + 1
                    for index in np.concatenate(
                        (
                            left.numbers[left_index],
                            right.numbers[right_index]
                        )
                    )
                )

                if (
                    best_numbers is None
                    or value > best_mass
                    or (
                        value == best_mass
                        and candidate < best_numbers
                    )
                ):

                    best_mass = value

                    best_numbers = candidate

    require(
        best_numbers is not None,
        "Nije pronadjena MAP kombinacija."
    )

    direct_mass = configuration_mass(
        z,
        best_numbers
    )

    require(
        np.isclose(
            direct_mass,
            best_mass,
            rtol=1.0e-11,
            atol=1.0e-12
        ),
        "MAP masa se razlikuje od direktne mase."
    )

    return (
        best_numbers,
        float(best_mass),
        visited
    )


# ================================================================
# MATHEMATICAL CHECKS
# ================================================================

def check_quantum_operator():

    operator = quantum_operator(
        INITIAL_ANGLES
    )

    identity = (
        operator.conj().T @ operator
    )

    require(
        np.allclose(
            identity,
            np.eye(4),
            atol=1.0e-12
        ),
        "Qiskit operator nije unitaran."
    )

    input_vector = np.array(
        [0.3, -0.5, 0.7, 0.2],
        dtype=np.complex128
    )

    input_vector /= np.linalg.norm(
        input_vector
    )

    state = Statevector(
        input_vector
    )

    evolved = state.evolve(
        quantum_circuit(INITIAL_ANGLES)
    )

    channel = amplitude_channel(
        INITIAL_ANGLES
    )

    contracted = np.dot(
        input_vector,
        channel
    )

    require(
        np.allclose(
            contracted,
            evolved.data[0],
            atol=1.0e-12
        ),
        "Qiskit amplituda i grupna simulacija nisu jednake."
    )


def check_parameter_shift():

    angles = INITIAL_ANGLES.copy()

    derivatives = amplitude_parameter_shift(
        angles
    )

    step = 1.0e-6

    for index in range(PARAMETER_COUNT):

        plus = angles.copy()
        minus = angles.copy()

        plus[index] += step
        minus[index] -= step

        numerical = (
            amplitude_channel(plus)
            - amplitude_channel(minus)
        ) / (2.0 * step)

        require(
            np.allclose(
                numerical,
                derivatives[index],
                rtol=1.0e-6,
                atol=1.0e-8
            ),
            "Parameter Shift izvod amplitude nije ispravan."
        )


def check_exact_moments():

    n = 10
    k = 4

    coordinate = np.arange(
        n,
        dtype=np.float64
    )

    z = (
        0.04 * np.sin(0.73 * coordinate)
        + 0.03j * np.cos(1.13 * coordinate)
    )

    z -= z.mean()

    pair_i, pair_j = np.triu_indices(
        n,
        1
    )

    singleton_mass = np.zeros(
        n,
        dtype=np.float64
    )

    pair_mass = np.zeros(
        (n, n),
        dtype=np.float64
    )

    total = 0.0

    for chosen in combinations(
        range(n),
        k
    ):

        indices = np.asarray(
            chosen,
            dtype=np.int64
        )

        mass = float(
            np.abs(
                1.0 + np.sum(z[indices])
            ) ** 2
        )

        total += mass

        singleton_mass[indices] += mass

        for first, second in combinations(
            chosen,
            2
        ):

            pair_mass[first, second] += mass

    expected_single = (
        singleton_mass / total
    )

    expected_pair = (
        pair_mass[pair_i, pair_j]
        / total
    )

    calculated_single, calculated_pair = exact_moments(
        z,
        k
    )

    calculated_log_z = exact_log_partition(
        z,
        k
    )

    require(
        np.isclose(
            np.log(total),
            calculated_log_z,
            atol=1.0e-11
        ),
        "Egzaktna normalizacija nije ispravna."
    )

    require(
        np.allclose(
            expected_single,
            calculated_single[0],
            atol=1.0e-11
        ),
        "Prvi momenti nisu jednaki enumeraciji."
    )

    require(
        np.allclose(
            expected_pair,
            calculated_pair[0],
            atol=1.0e-11
        ),
        "Drugi momenti nisu jednaki enumeraciji."
    )

    require(
        np.isclose(
            calculated_single.sum(),
            k,
            atol=1.0e-11
        ),
        "Zbir prvih momenata nije ispravan."
    )

    require(
        np.isclose(
            calculated_pair.sum(),
            math.comb(k, 2),
            atol=1.0e-11
        ),
        "Zbir drugih momenata nije ispravan."
    )


def check_full_gradient():

    history = np.zeros(
        (14, N),
        dtype=np.float64
    )

    for t in range(len(history)):

        positions = (
            3 * t
            + 5 * np.arange(K)
        ) % N

        history[t, positions] = 1.0

    inputs = construct_inputs(
        history,
        SETTINGS[0]
    )

    x = inputs[:-1]

    y = history[1:]

    angles = INITIAL_ANGLES.copy()

    _, gradient = objective_and_gradient(
        angles,
        x,
        y,
        1.0
    )

    step = 1.0e-5

    numerical = np.empty(
        PARAMETER_COUNT,
        dtype=np.float64
    )

    for index in range(PARAMETER_COUNT):

        plus = angles.copy()
        minus = angles.copy()

        plus[index] += step

        minus[index] -= step

        plus_loss, _ = objective_and_gradient(
            plus,
            x,
            y,
            1.0
        )

        minus_loss, _ = objective_and_gradient(
            minus,
            x,
            y,
            1.0
        )

        numerical[index] = (
            plus_loss - minus_loss
        ) / (2.0 * step)

    require(
        np.allclose(
            numerical,
            gradient,
            rtol=2.0e-5,
            atol=2.0e-8
        ),
        "Kompletan Quantum Least Squares gradijent nije ispravan."
    )


def check_exact_decoder():

    n = 13

    coordinate = np.arange(
        n,
        dtype=np.float64
    )

    z = (
        0.07 * np.sin(0.81 * coordinate)
        + 0.05j * np.cos(0.47 * coordinate)
    )

    z -= z.mean()

    for cardinality, max_run in (
        (3, 2),
        (5, 3),
        (7, 4)
    ):

        best_mass = -np.inf

        best_numbers = None

        count = 0

        for candidate in combinations(
            range(1, n + 1),
            cardinality
        ):

            if longest_run(candidate) > max_run:
                continue

            count += 1

            mass = configuration_mass(
                z,
                candidate
            )

            if mass > best_mass:

                best_mass = mass
                best_numbers = candidate

        numbers, mass, visited = exact_global_map(
            z,
            cardinality=cardinality,
            max_run=max_run,
            split=6
        )

        require(
            visited == count,
            "MAP nije obuhvatio sve dozvoljene kombinacije."
        )

        require(
            np.isclose(
                mass,
                best_mass,
                atol=1.0e-12
            ),
            "MAP maksimum nije jednak direktnoj enumeraciji."
        )

        require(
            numbers == best_numbers,
            "MAP kombinacija nije jednaka direktnoj enumeraciji."
        )


def check_causal_inputs():

    history = np.zeros(
        (20, N),
        dtype=np.float64
    )

    for t in range(len(history)):

        positions = (
            4 * t
            + 5 * np.arange(K)
        ) % N

        history[t, positions] = 1.0

    modified = history.copy()

    modified[13:] = np.roll(
        modified[13:],
        2,
        axis=1
    )

    first = construct_inputs(
        history,
        SETTINGS[1]
    )

    second = construct_inputs(
        modified,
        SETTINGS[1]
    )

    require(
        np.allclose(
            first[:13],
            second[:13],
            atol=1.0e-13
        ),
        "Buduca kola menjaju ranije kvantne ulaze."
    )


def run_internal_checks():

    check_quantum_operator()

    check_parameter_shift()

    check_exact_moments()

    check_full_gradient()

    check_exact_decoder()

    check_causal_inputs()


# ================================================================
# CHRONOLOGICAL MODEL SELECTION
# ================================================================

def chronological_boundaries(size):

    train_end = int(
        TRAIN_FRACTION * size
    )

    validation_end = int(
        (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        ) * size
    )

    require(
        2 < train_end < validation_end < size,
        "Neispravna hronoloska podela."
    )

    return (
        train_end,
        validation_end
    )


def select_model(history):

    size = len(history)

    train_end, validation_end = chronological_boundaries(
        size
    )

    best = None

    for settings in SETTINGS:

        inputs = construct_inputs(
            history,
            settings
        )

        training_inputs = inputs[
            :train_end - 1
        ]

        training_targets = history[
            1:train_end
        ]

        validation_inputs = inputs[
            train_end - 1:validation_end - 1
        ]

        validation_targets = history[
            train_end:validation_end
        ]

        angles = fit_quantum_model(
            training_inputs,
            training_targets,
            settings,
            INITIAL_ANGLES
        )

        validation_ls, validation_nll = evaluate_model(
            validation_inputs,
            validation_targets,
            angles
        )

        if DETAILS:

            print(
                "PARAMETRI  |",
                settings
            )

            print(
                f"VALID LS   | {validation_ls:.10f}"
            )

            print(
                f"VALID NLL  | {validation_nll:.10f}"
            )

        # Same validation loss for every candidate.
        # NLL resolves a tie.

        selection_key = (
            validation_ls,
            validation_nll
        )

        if (
            best is None
            or selection_key < best["key"]
        ):

            best = {
                "key": selection_key,
                "settings": settings,
                "angles": angles.copy(),
                "validation_ls": validation_ls,
                "validation_nll": validation_nll
            }

    require(
        best is not None,
        "Nije izabran kvantni model."
    )

    return best


# ================================================================
# FINAL QUANTUM PREDICTION
# ================================================================

def final_amplitudes(
    last_input,
    angles
):

    channel = amplitude_channel(
        angles
    )

    z = quantum_amplitudes(
        last_input,
        channel
    )

    require(
        z.shape == (N,),
        "Neispravna dimenzija NEXT amplituda."
    )

    require(
        np.abs(np.sum(z)) < 1.0e-10,
        "NEXT amplitude nisu centrirane."
    )

    require(
        np.max(np.abs(z)) <= (
            AMPLITUDE_LIMIT / K
            + 1.0e-11
        ),
        "Prekoracen opseg NEXT amplituda."
    )

    # Direct Statevector confirmation of the predictive
    # quantum transition for every nonzero local input.

    circuit = quantum_circuit(
        angles
    )

    for index in range(N):

        vector = last_input[index]

        norm = np.linalg.norm(
            vector
        )

        if norm < EPS:

            require(
                np.abs(z[index]) < 1.0e-12,
                "Nulta ulazna amplituda nije sacuvana."
            )

            continue

        state = Statevector(
            vector / norm
        )

        evolved = state.evolve(
            circuit
        )

        direct = (
            norm * evolved.data[0]
        )

        require(
            np.isclose(
                direct,
                z[index],
                atol=1.0e-11
            ),
            "NEXT Qiskit amplituda nije konzistentna."
        )

        # Use the direct Qiskit simulation in final prediction.

        z[index] = direct

    return z


def check_final_distribution(z):

    single, pair = exact_moments(
        z
    )

    require(
        np.all(single >= -1.0e-12)
        and np.all(single <= 1.0 + 1.0e-12),
        "Neispravne pojedinacne verovatnoce."
    )

    require(
        np.all(pair >= -1.0e-12)
        and np.all(pair <= 1.0 + 1.0e-12),
        "Neispravne verovatnoce parova."
    )

    require(
        np.isclose(
            np.sum(single),
            K,
            atol=1.0e-10
        ),
        "Zbir pojedinacnih verovatnoca nije sedam."
    )

    require(
        np.isclose(
            np.sum(pair),
            PAIR_COUNT,
            atol=1.0e-10
        ),
        "Zbir verovatnoca parova nije 21."
    )

    incidence = np.zeros(
        N,
        dtype=np.float64
    )

    np.add.at(
        incidence,
        PAIR_I,
        pair[0]
    )

    np.add.at(
        incidence,
        PAIR_J,
        pair[0]
    )

    require(
        np.allclose(
            incidence,
            (K - 1) * single[0],
            atol=1.0e-10
        ),
        "Prvi i drugi momenti nisu konzistentni."
    )


# ================================================================
# PROCESS ONE CSV
# ================================================================

def process_file(path):

    draws = read_csv(
        path
    )

    history = occupancy_history(
        draws
    )

    size = len(history)

    _, validation_end = chronological_boundaries(
        size
    )

    selected = select_model(
        history
    )

    settings = selected["settings"]

    inputs = construct_inputs(
        history,
        settings
    )

    # ------------------------------------------------------------
    # REFIT ON TRAIN AND VALIDATION
    # ------------------------------------------------------------

    test_angles = fit_quantum_model(
        inputs[:validation_end - 1],
        history[1:validation_end],
        settings,
        selected["angles"]
    )

    # ------------------------------------------------------------
    # INDEPENDENT CHRONOLOGICAL TEST
    # ------------------------------------------------------------

    test_ls, test_nll = evaluate_model(
        inputs[validation_end - 1:-1],
        history[validation_end:],
        test_angles
    )

    # ------------------------------------------------------------
    # FINAL TRAINING ON EVERY KNOWN TRANSITION
    # ------------------------------------------------------------

    final_angles = fit_quantum_model(
        inputs[:-1],
        history[1:],
        settings,
        test_angles
    )

    # ------------------------------------------------------------
    # NEXT
    # ------------------------------------------------------------

    z = final_amplitudes(
        inputs[-1],
        final_angles
    )

    check_final_distribution(
        z
    )

    numbers, maximum_mass, visited = exact_global_map(
        z
    )

    validate_next(
        numbers
    )

    log_partition = float(
        exact_log_partition(z)
    )

    next_log_probability = (
        math.log(maximum_mass)
        - log_partition
    )

    require(
        next_log_probability <= 1.0e-12,
        "NEXT verovatnoca je veca od jedan."
    )

    require(
        0 < visited <= TOTAL_COMBINATIONS,
        "Neispravan broj pregledanih kombinacija."
    )

    if DETAILS:

        print(
            f"ISTORIJA   | {size}"
        )

        print(
            f"PRELAZI    | {size - 1}"
        )

        print(
            f"MAP SEARCH | {visited}"
        )

        print(
            f"LOG Z      | {log_partition:.12f}"
        )

        print(
            f"LOG P MAP  | {next_log_probability:.12f}"
        )

    return Result(
        path=path,
        validation_nll=selected["validation_nll"],
        test_nll=test_nll,
        validation_ls=selected["validation_ls"],
        test_ls=test_ls,
        settings=settings,
        angles=final_angles,
        amplitudes=z.copy(),
        next_numbers=numbers,
        next_log_probability=next_log_probability
    )


# ================================================================
# OUTPUT
# ================================================================

def print_header():

    print(SEPARATOR)
    print("Quantum Least Squares V1")
    print("Qiskit Variational Circuit | Parameter Shift")
    print("39 Single Moments | 741 Pair Moments")
    print("Coherent Seven-Body Amplitude | Exact Global MAP")
    print(SEPARATOR)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | LS {result.validation_ls:.8f} "
        f"| NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | LS {result.test_ls:.8f} "
        f"| NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )

    if DETAILS:

        print(
            "UGLOVI     |",
            np.array2string(
                result.angles,
                precision=7
            )
        )

        print(
            f"SHORT      | {result.settings.short_memory:.6f}"
        )

        print(
            f"LONG       | {result.settings.long_memory:.6f}"
        )

        print(
            f"PAIR       | {result.settings.pair_weight:.6f}"
        )


# ================================================================
# IDENTICAL NEXT DIAGNOSTICS
# ================================================================

def compare_identical_results(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.next_numbers != second.next_numbers:
            continue

        first_single, first_pair = exact_moments(
            first.amplitudes
        )

        second_single, second_pair = exact_moments(
            second.amplitudes
        )

        single_difference = float(
            np.max(
                np.abs(
                    first_single - second_single
                )
            )
        )

        pair_difference = float(
            np.max(
                np.abs(
                    first_pair - second_pair
                )
            )
        )

        amplitude_difference = float(
            np.max(
                np.abs(
                    first.amplitudes - second.amplitudes
                )
            )
        )

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if (
            single_difference < 1.0e-12
            and pair_difference < 1.0e-12
        ):

            print(
                "UPOZORENJE: prvi i drugi momenti su isti."
            )

        else:

            print(
                "Razliciti kvantni momenti daju isti MAP."
            )

        if DETAILS:

            print(
                f"AMPLITUDE  | {amplitude_difference:.12e}"
            )

            print(
                f"SINGLE     | {single_difference:.12e}"
            )

            print(
                f"PAIR       | {pair_difference:.12e}"
            )


# ================================================================
# MAIN
# ================================================================

def main():

    print_header()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks()

        if DETAILS:

            print("INTERNE PROVERE | OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == len(FILES),
        "Nisu obradjena sva tri CSV fajla."
    )

    compare_identical_results(
        results
    )

    print()

    print(SEPARATOR)


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Least Squares V1
Qiskit Variational Circuit | Parameter Shift
39 Single Moments | 741 Pair Moments
Coherent Seven-Body Amplitude | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | LS 1.79224048 | NLL 16.54994889
TEST       | LS 1.79228359 | NLL 16.55064384
NEXT       | 14 22 24 25 26 27 29

loto7_4744_k103_loto_2994.csv
VALIDACIJA | LS 1.79225744 | NLL 16.55022827
TEST       | LS 1.79229710 | NLL 16.55091029
NEXT       | 02 05 20 25 32 33 35

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | LS 1.79213358 | NLL 16.54746019
TEST       | LS 1.79212439 | NLL 16.54787805
NEXT       | 04 07 13 21 28 31 34

==================================================================
"""



"""
Koristim princip najmanjih kvadrata za minimizaciju razlike između prediktivnih kvantnih verovatnoća i stvarnih istorijskih ishoda.
- Qiskit parametarsko kvantno kolo.
- Kvadratna greška pojedinačnih brojeva i njihovih parova.
- Kvantno računanje gradijenata metodom Parameter Shift.
- Zajednička raspodela sedam brojeva i globalni MAP.
Optimizujem ukupnu kvadratnu grešku istorijskih prelaza.

Pravila i izvod gradijenta za pojedinačne brojeve i parove.


- Qiskit parametarsko kolo sa šest naučivih uglova.
- Least Squares za 39 pojedinačnih brojeva i 741 par.
- Parameter Shift za izvode kvantnih amplituda.
- Koherentna interferencija svih sedam izabranih brojeva.
- Egzaktna normalizacija i globalni MAP.
- Bez klasičnog ML regresora.

Klasični optimizator podešava uglove kvantnog kola. 
Prediktivnu raspodelu određuju njegove kompleksne amplitude.
"""
