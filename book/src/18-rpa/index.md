# The random phase approximation {#rpa}

This chapter covers the direct random phase approximation (dRPA): the
energy three ways (@sec:drpa-three-ways), the imaginary-frequency grids it
is integrated on, with an estimate of their error (@sec:quadratures), the projective dielectric
eigenpotentials (PDEP, @sec:pdep) and their open-shell form
(@sec:open-shell-dielectric), the Laplace form of the response function
(@sec:laplace-ao-chi0), the amplitude-threshold local approximation
(@sec:local-drpa), and RPA with the full TDHF kernel (@sec:rpax-plasmon).
The analytic gradient is section @sec:rpa-gradient.

Sections @sec:drpa-three-ways and @sec:quadratures are prerequisites for
the rest. Sections @sec:open-shell-dielectric to @sec:local-drpa are
independent of each other.

| Index | Range |
|---|---|
| $i, j$ | active occupied orbitals |
| $a, b$ | virtual orbitals |
| $P, Q$ | auxiliary functions |
| $\xi, \eta$ | PDEP modes |
| $k$ | imaginary-frequency node $u_k$, weight $w_k$ |
