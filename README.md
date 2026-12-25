# Real tensors of format 2 x m x n with all singular vector tuples real

Every real tensor format 2 x m x n has a tensor whose singular vector tuples are all real. This repository holds a short paper with the proof, the code that checks it, and interval certificates for explicit examples.

**Authorship and review.** The proof, the computer checks and the paper were produced with an AI system (Claude, by Anthropic), working at the direction of Apple Lamps. No expert has reviewed the argument yet. Corrections are welcome.

## The question

A generic tensor has a fixed number of complex singular vector tuples, the critical points of its best rank-one approximation, counted by Friedland and Ottaviani (2014). Problem 12 of F. Gesmundo, [Geometry of Tensors: Open problems and research directions](https://arxiv.org/abs/2304.10570) (arXiv:2304.10570, section 2.3), asks whether some real tensor has all of them real. Kozhasov (2018) settled the symmetric version. We found no earlier answer for non-symmetric formats beyond matrices and the 2 x 2 x 2 case.

## The result

For every m and n there is a real 2 x m x n tensor with all c(2,m,n) singular vector tuples real, where c(2,m,n) = m(2m-1) when m = n and 2m^2 when m < n. Such tensors fill an open set.

The construction takes the two slices to be diag(cos p_i) and diag(sin p_i) for generic phases p_i, then adds a small generic perturbation. The squared singular values of the pencil A cos t + B sin t then trace translates of one cosine. Each crossing of two curves becomes an avoided crossing with two real critical points, and the total matches the Friedland-Ottaviani count. This answers Problem 12 for every three-way format with a side of length 2.

## What stays open

Formats with no side of length 2, starting with 3 x 3 x 4 (the best found so far has 51 of 55 tuples real), and tensors of order four or more, starting with 2 x 2 x 2 x 2 (best found: 16 of 24). A 3 x 3 x 3 example with all 37 tuples real is certified here, but the method of the paper does not extend to three slices.

## Files

| Path | Contents |
|---|---|
| `fully_real_2xmxn.pdf` | The paper (7 pages) |
| `fully_real_2xmxn.tex` | LaTeX source (pdflatex, run twice) |
| `code/certify.py` | Interval certificate (Krawczyk test, 140-bit) that a tensor has c distinct, nondegenerate, real singular vector tuples |
| `code/run_checks.py` | Reruns every certificate in Table 1 of the paper |
| `code/construct.py` | Builds the tensor of Section 4 for any m <= n and finds its real tuples |
| `code/amp_test.py` | The slope-rule test from Section 5 |
| `data/` | The certified tensors, plus a random control tensor that must fail |
| `certificates/` | Output of `run_checks.py`: exact integer tensors (divide by 2^30), certified roots and `summary.txt` |

## Running the checks on Windows

```
python -m pip install numpy mpmath sympy
python code\run_checks.py
```

This takes under a minute. Every line should end in ALL REAL except the control, which reports 9 of 15. To build and certify a new size, for example 2 x 7 x 8:

```
python code\construct.py 7 8 1e-4 1 my_2x7x8.json
python code\certify.py my_2x7x8.json my_results
```

## References

- S. Friedland and G. Ottaviani, The number of singular vector tuples and uniqueness of best rank-one approximation of tensors, Found. Comput. Math. 14 (2014), 1209-1242.
- F. Gesmundo, Geometry of Tensors: Open problems and research directions, arXiv:2304.10570 (2023).
- K. Kozhasov, On fully real eigenconfigurations of tensors, SIAM J. Appl. Algebra Geom. 2 (2018), 339-347.
