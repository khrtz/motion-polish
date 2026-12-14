import numpy as np

from motion_polish import quat as Q


def rand_q(n, seed=0):
    rng = np.random.default_rng(seed)
    return Q.normalize(rng.normal(size=(n, 4)))


def test_mul_inverse_and_rotate():
    q = rand_q(50)
    v = np.random.default_rng(1).normal(size=(50, 3))
    np.testing.assert_allclose(Q.rotate(Q.mul(Q.inv(q), q), v), v, atol=1e-12)
    m = Q.to_matrix(q)
    np.testing.assert_allclose(np.einsum("nij,nj->ni", m, v), Q.rotate(q, v), atol=1e-12)
    np.testing.assert_allclose(np.abs(np.sum(Q.from_matrix(m) * q, -1)), 1.0, atol=1e-9)


def test_exp_log_roundtrip_and_angle():
    q = rand_q(100, 2)
    q = np.where(q[:, :1] < 0, -q, q)
    np.testing.assert_allclose(Q.exp(Q.log(q)), q, atol=1e-9)
    a = Q.from_axis_angle(np.array([0, 1.0, 0]), np.radians(30))
    b = Q.from_axis_angle(np.array([0, 1.0, 0]), np.radians(100))
    assert abs(np.degrees(Q.angle(a, b)) - 70) < 1e-9
    np.testing.assert_allclose(np.degrees(Q.angle(a, Q.slerp(a, b, np.array(0.5)))), 35, atol=1e-9)


def test_euler_roundtrip_bvh_order():
    q = rand_q(30, 3)
    e = Q.to_euler("ZXY", q)
    back = Q.from_euler("ZXY", e)
    np.testing.assert_allclose(np.abs(np.sum(back * q, -1)), 1.0, atol=1e-9)


def test_continuity_flips_signs():
    q = rand_q(1, 4).repeat(10, 0)
    q[3::2] *= -1
    c = Q.continuous(q)
    assert np.all(np.sum(c[1:] * c[:-1], -1) > 0)


def test_between_and_frames():
    u = np.array([1.0, 0, 0])
    v = np.array([0, 0, -1.0])
    np.testing.assert_allclose(Q.rotate(Q.between(u, v), u), v, atol=1e-12)
    np.testing.assert_allclose(Q.rotate(Q.between(u, -u), u), -u, atol=1e-9)
    f = Q.from_frame(np.array([0, 0, 1.0]), np.array([0, 1.0, 0.3]))
    np.testing.assert_allclose(Q.rotate(f, np.array([0, 1.0, 0])), [0, 0, 1], atol=1e-12)
