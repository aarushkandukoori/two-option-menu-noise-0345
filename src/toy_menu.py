"""Toy two-option menu mechanics on synthetic data (standard library only).

This is a toy illustration on synthetic data only. Inspired by Dai et al.,
The Power of Two Choices in Dynamic Pricing: As Good As Full Feedback,
Instance-Wise (arXiv:2611.10345). The value distribution, the menu
parameters and the noisy choice model are this toy's own choices.

Setup used here:
  * customer values v are drawn from Beta(2, 2) on [0, 1]
  * a menu option is (allocation probability, expected payment)
  * the outside option (0, 0) is always available
  * a customer picks the option with the largest utility alloc * v - payment,
    either exactly or with logit noise of temperature tau

Customers are independent given the menu, so the number of customers picking
each option is multinomial with the choice probabilities below. The demo
draws those counts directly. That has exactly the same distribution as
simulating customers one by one, and it keeps a pure-Python version fast.
"""
import math


def cdf(v):
    """CDF of Beta(2, 2): F(v) = 3 v^2 - 2 v^3 on [0, 1]."""
    v = min(max(v, 0.0), 1.0)
    return 3.0 * v * v - 2.0 * v ** 3


def pdf(v):
    """Density of Beta(2, 2): f(v) = 6 v (1 - v) on [0, 1]."""
    if v < 0.0 or v > 1.0:
        return 0.0
    return 6.0 * v * (1.0 - v)


def revenue(p):
    """Expected revenue of a posted price p: R(p) = p * (1 - F(p))."""
    return p * (1.0 - cdf(p))


def monopoly_price():
    """Revenue-maximizing posted price for Beta(2, 2).

    R'(p) = 1 - F(p) - p f(p) = 8 p^3 - 9 p^2 + 1 = (p - 1)(8 p^2 - p - 1),
    so the interior maximizer is p* = (1 + sqrt(33)) / 16.
    """
    return (1.0 + math.sqrt(33.0)) / 16.0


def menu_options(a, b, q):
    """Two-option menu plus the outside option, as (alloc, pay) tuples.

    Option 0 is the outside option (0, 0).
    Option 1 is a lottery: allocation q at payment q * a.
    Option 2 is the full item: allocation 1 at payment (1 - q) * b + q * a.

    With exact choice, a customer picks the lottery over nothing when v >= a,
    and the full item over the lottery when (1 - q) v >= (1 - q) b, i.e. v >= b.
    So the chosen option tells the seller which of [0, a), [a, b), [b, 1]
    contains v. Expected revenue is (1 - q) R(b) + q R(a), which is the same
    as posting price a with probability q and price b otherwise.
    """
    if not (0.0 < q < 1.0 and 0.0 <= a < b <= 1.0):
        raise ValueError("need 0 < q < 1 and 0 <= a < b <= 1")
    alloc = (0.0, q, 1.0)
    pay = (0.0, q * a, (1.0 - q) * b + q * a)
    return alloc, pay


def _expect(fn, k, n=20000):
    """E[fn(V)] for V ~ Beta(2, 2), fn returning k numbers (Simpson's rule)."""
    if n % 2:
        n += 1
    h = 1.0 / n
    acc = [0.0] * k
    for i in range(n + 1):
        v = i * h
        wgt = 1.0 if i in (0, n) else (4.0 if i % 2 else 2.0)
        d = wgt * pdf(v)
        if d == 0.0:
            continue
        vals = fn(v)
        for j in range(k):
            acc[j] += d * vals[j]
    return [x * h / 3.0 for x in acc]


def menu_choice_probs(a, b, q, tau):
    """Probability that a random Beta(2, 2) customer picks options 0, 1, 2.

    tau <= 0: exact utility maximization, giving the intervals [0, a), [a, b),
    [b, 1]. tau > 0: logit choice, P(option k | v) proportional to
    exp(u_k(v) / tau), averaged over v by numerical integration.
    """
    alloc, pay = menu_options(a, b, q)
    if tau <= 0:
        fa, fb = cdf(a), cdf(b)
        return [fa, fb - fa, 1.0 - fb]

    def probs_at(v):
        u = [al * v - pa for al, pa in zip(alloc, pay)]
        m = max(u)
        w = [math.exp((x - m) / tau) for x in u]
        s = sum(w)
        return [x / s for x in w]

    p = [min(max(x, 0.0), 1.0) for x in _expect(probs_at, 3)]
    s = sum(p)
    return [x / s for x in p]


def buy_prob(price, tau):
    """Probability that a random customer buys at a posted price.

    tau <= 0: exact, P(v >= price). tau > 0: logit against the outside option,
    P(buy | v) = 1 / (1 + exp(-(v - price) / tau)).
    """
    if tau <= 0:
        return 1.0 - cdf(price)

    def p_at(v):
        z = (v - price) / tau
        if z >= 0:
            return [1.0 / (1.0 + math.exp(-z))]
        e = math.exp(z)
        return [e / (1.0 + e)]

    return min(max(_expect(p_at, 1)[0], 0.0), 1.0)


def binomial(rng, n, p):
    """Exact Binomial(n, p) draw by inversion, searching outward from the mode.

    Uses a single rng.random() call per draw, so results depend only on the
    seed of the random.Random generator.
    """
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    if p > 0.5:
        return n - binomial(rng, n, 1.0 - p)
    m = min(int((n + 1) * p), n)
    log_pm = (math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(n - m + 1)
              + m * math.log(p) + (n - m) * math.log1p(-p))
    pm = math.exp(log_pm)
    ratio = p / (1.0 - p)
    u = rng.random() - pm
    if u <= 0.0:
        return m
    lo_k, lo_p, hi_k, hi_p = m, pm, m, pm
    while lo_k > 0 or hi_k < n:
        if lo_k > 0:
            lo_p *= lo_k / ((n - lo_k + 1) * ratio)
            lo_k -= 1
            u -= lo_p
            if u <= 0.0:
                return lo_k
        if hi_k < n:
            hi_p *= (n - hi_k) * ratio / (hi_k + 1)
            hi_k += 1
            u -= hi_p
            if u <= 0.0:
                return hi_k
    return m  # only reached through floating-point round-off


def multinomial(rng, n, probs):
    """Exact Multinomial(n, probs) draw via sequential binomials."""
    counts = []
    rest_n, rest_p = n, 1.0
    for p in probs[:-1]:
        if rest_n == 0 or rest_p <= 0.0:
            c = 0
        else:
            c = binomial(rng, rest_n, min(1.0, max(0.0, p / rest_p)))
        counts.append(c)
        rest_n -= c
        rest_p -= p
    counts.append(rest_n)
    return counts
