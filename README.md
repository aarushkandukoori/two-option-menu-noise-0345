# Lottery Weight and Choice Noise in a Two Option Pricing Menu

A toy sweep showing how the lottery weight in a two-option menu trades revenue cost against how well customer choices reveal an interval of values, with and without logit choice noise.

Inspired by Dai et al., The Power of Two Choices in Dynamic Pricing: As Good As Full Feedback, Instance-Wise (arXiv:2611.10345). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/two-option-menu-noise-0345/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Exploration price a (value units) | 0.25 |
| Exploit price b, toy monopoly price (value units) | 0.4215 |
| Revenue gap R(b) minus R(a) (revenue per customer) | 0.04904 |
| Logit noise temperature | 0.01 |
| Analytic menu revenue cost at q = 0.05 | 0.002452 |
| Simulated menu revenue cost at q = 0.05 | 0.002445 |
| Menu F(a) RMSE, exact choices, q = 0.05 | 0.00239 |
| Posted price F(a) RMSE, exact choices, q = 0.05 | 0.01192 |
| Menu F(a) RMSE, noisy choices, q = 0.05 | 0.02983 |
| Posted price F(a) RMSE, noisy choices, q = 0.05 | 0.01411 |
| Menu F(a) bias, noisy choices, q = 0.05 | 0.02971 |
| Smallest q where noisy menu RMSE is at most posting's | 0.4 |

- With exact choices, the toy menu's F(a) estimate had an RMSE between 0.00235 and 0.00296 at every lottery weight q tested, while the randomized posted price ranged from 0.03921 at q = 0.005 down to 0.00321 at q = 0.4.
- The simulated revenue cost of the menu tracked the analytic cost q(R(b)-R(a)) closely for larger q, for example 0.002445 against 0.002452 at q = 0.05. At the smallest q values the simulated cost was noisier (0.000391 against 0.000245 at q = 0.005).
- With logit noise at temperature 0.010, the menu estimate became much less accurate at small q. At q = 0.05 its RMSE was 0.02983, compared with 0.01411 for the noisy posted price.
- Most of that noisy-menu error came from bias. At q = 0.05 the F(a) estimate was off by +0.02971 on average, which fits the idea that a small q shrinks the lottery-versus-nothing utility gap and blurs the interval.
- In this grid, the noisy menu matched or beat the noisy posted price in RMSE only at the largest weight tested, q = 0.4 (0.00367 against 0.00530).

## Limits

- Everything runs on synthetic Beta(2,2) values that the code generates. It uses none of the paper's data and makes no comparison with any number in the paper.
- The demo uses one value distribution, one exploration point a = 0.250, one noise temperature (0.010) and a coarse grid of q values, so the crossover point at q = 0.4 is specific to this setup.
- The demo is a toy illustration of one idea and does not test the paper's method or its guarantees.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
