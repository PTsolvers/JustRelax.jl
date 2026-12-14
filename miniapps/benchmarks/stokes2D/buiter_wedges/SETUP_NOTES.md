# Buiter et al. (2016) brittle thrust wedges: verified setup

Sources:
- [P] Buiter et al. (2016), J. Struct. Geol. 92, 140-177, doi:10.1016/j.jsg.2016.03.003.
  Full text (author version, 39 p.) from Utrecht repository:
  https://dspace.library.uu.nl/handle/1874/342653 (bitstream 7e89276d-...). Text extracted with pdftotext.
- [A] ASPECT benchmarks/buiter_et_al_2016_jsg (main branch): README, exp_1.prm,
  doc/buiter_et_al_2016_jsg.md, doc/velocity_bc.part.prm, doc/convergence.part.prm.

## Materials (Table 1 of [P], "Numerical" column)

| | quartz sand | corundum sand |
|---|---|---|
| density | 1560 kg/m3 | 1890 kg/m3 |
| peak friction φp | 36° | 36° |
| dynamic-stable friction φs | 31° | 31° |
| cohesion C | 30 Pa | 30 Pa |
| boundary friction peak φpb | 16° | 24° |
| boundary friction stable φsb | 14° | 23° |
| boundary cohesion Cb | 30 Pa | 30 Pa |
| dilation | 0 | 0 |

Whole model [P, Table 1]: background viscosity 1e12 Pa s, g = 9.81 m/s2, dt = 3.6 s,
air viscosity 1e4 Pa s, air density 0 (where used).
Softening [P, Sec. 3.2]: linear decrease of φp -> φs over finite strain 0.5-1.0
(finite strain = sqrt(1/2 ε'ij ε'ij) of the deviatoric strain tensor). Boundary
friction also softens (φpb -> φsb). Cohesion is not softened. Elasticity ignored in
the reference setup ("bulk moduli ... hundreds MPa to GPa, stresses 1-1000 Pa").

## Experiment 1 (stable wedge) [P, Sec. 4.1, Fig. 3a, Table 2]

- Quartz sand wedge, horizontal base (β = 0), surface slope α = 20°, height 3 cm at the
  mobile wall, length 8.24 cm (toe at 5 cm from the left of a 13.24 cm domain;
  tan 20° * 8.24 = 3.0 cm). Domain excl. boundary layers 13.24 x 3.00 cm for
  continuum codes with air.
- Mobile wall on the right, 2.5 cm/h = 6.9444e-6 m/s, pushing leftward; wall in direct
  contact with the base (sharp velocity discontinuity at the corner; "no exit slot").
- Reported after 4 cm of translation (outputs every 0.5 cm). Expect: slope stays 20°,
  no internal deformation, vrms = 6.9444e-6 m/s, Wi = Wg = 0,
  applied force Fa = 0.5 ρ g A tan(φb) + Cb L = 7.9 N/m (A = 8.24 x 3 cm, φb = 16°).
  Codes reported 19-20° slope at 4 cm (Fig. 4); force 1.6-13.7 N/m (Table A.5).
- Boundary friction: layer codes (ELEFANT, GALE, I3VIS, MILAMIN_VEP, SDEM, Sdvig, SOPALE)
  use a frictional layer inside the domain with boundary-friction properties
  (thickness 1-4 elements; MILAMIN_VEP 1 mm; Sdvig 0.6 mm; I3VIS 2 cells); others use a
  frictional boundary condition. MILAMIN_VEP smooths the wall/base discontinuity over
  one element. Sticky air codes: I3VIS, Sdvig, GALE, ELEFANT, MILAMIN_VEP, pTatin (Table 2).

## ASPECT exp_1.prm [A] (deviates from [P] in places)

- Box 15 x 3.5 cm, 300 x 70 cells (0.5 mm). Bottom no-slip, left free-slip, top open.
- Right boundary: Vx = -2.5 cm/h above y = th = 2 mm, linear ramp to 0 below.
- Fields: sand (x in [5, 13.24) cm, y <= tan20 (x - 5 cm), y >= 2 mm), "bound" (2 mm base
  layer y <= 2 mm and 0.5 mm wall layer x in [13.24, 13.29) cm), rigid "block" x >= 13.29 cm,
  sticky air (ρ = 0) elsewhere. Note: sand sits on top of the 2 mm layer, so the toe is
  at x = 5.55 cm and the wedge is 2.82 cm tall at the wall in this file.
- Visco-plastic: sand φ = 36° -> 36*0.861 = 31° over total strain 0.5-1.0, C = 30 Pa,
  ρ 1560; bound φ = 1.6° (!), C = 3 Pa, ρ 3100 (differs from [P]'s 16°/30 Pa);
  block C = 1e18 (rigid), ρ 1560; air ρ 0. Viscosity 1e4-1e12 Pa s (doc: min 1e5).
- End time 14400 s (10 cm) although its doc text says 4 cm.

## Unverified / ambiguities
- Exact layer thicknesses used by each code beyond those quoted above.
- Whether the wall-contact friction equals the base friction in every code
  ([P] Table 1 lists one "boundary friction" for quartz sand; used for base and walls).

## Experiment 2 (unstable wedge) — appended by the exp-2 agent
Sources: [P] text in scratchpad/buiter_pdf/paper.txt (Sec. 3.3, 5.1-5.4, Fig. 3b, Tables 1, 3, A.7-A.9);
[A2] ASPECT exp_2_high_resolution.prm / exp_2_low_resolution.prm / README (raw.githubusercontent.com, main).

Setup [P Fig. 3b, Sec. 5.1]: three horizontal layers 1.0 cm quartz / 1.0 cm corundum / 1.0 cm quartz
(3 cm total, quartz at bottom and top), length 35 cm; mobile vertical wall on the right moving left at
2.5 cm/h, wall in direct contact with base (sharp velocity discontinuity, no exit slot); 10 cm shortening.
Materials = Table 1 above. Basal friction = quartz-sand-on-foil boundary friction (16 -> 14 deg), and
"all codes also used the boundary friction for quartz sand on foil for the front- and backwalls" [P 5.1].
Elasticity: none, except Elfen E = 5e6 Pa [P Table 3]. Resolutions 128x32 ... 700x120 [P Table 3, A.7].

ASPECT [A2]: box 36 x 8 cm, 180 x 40 cells (2 mm; high-res 0.5 mm). 2 mm "bound" base layer (y < 2 mm),
quartz 2-12 mm, corundum 12-22 mm, quartz 22-32 mm (sand on top of the bound layer; x <= 35 cm),
2 mm bound wall layer x in (35, 35.2] cm, rigid block x > 35.2 cm, sticky air above 32 mm.
phi = 36 (sand, both) and 16 (bound) with weakening factors 0.861 / 0.875 (-> 31 / 14 deg) over total
strain 0.5-1.0; C = 30 Pa everywhere (block 1e18). Densities qsand 1560, csand 1890, bound 1560,
block 3000, air 0 (mapping by field order, inferred). Right boundary Vx = -2.5 cm/h, ramped linearly to 0
below y = 2 mm; bottom no-slip; left free-slip; top open. Viscosity 1e4/1e5 .. 1e12 Pa s. End 14400 s.

Theory [P Sec. 3.3]: phi = 36, psi = 0, sigma1 horizontal: Roscoe 45, Arthur 36, Coulomb 27 deg
(forward and backward identical). With sigma1 at 6 deg to the base (critical wedge): fwd/back
Roscoe 39/51, Coulomb 21/33, Arthur 30/42. Critical taper (lower): 4.8 deg cohesionless (phi 31, phib 14),
4.1 deg with depth-dependent cohesion; upper 29.2 / 36.8 deg [P Sec. 5.1].

Published numerical results:
- First thrusts form at 0.2-0.75 cm shortening; initial structure is a pop-up near the mobile wall [P 5.2, A.8].
- First forward-thrust dips (2-D continuum codes, all resolutions) [P Table A.8]: bottom 20-44, middle
  24-45, top 29-47 deg; first backward thrust: bottom 34-54, middle 37-54, top 39-55 deg. Backward thrusts
  steeper than forward; forward thrusts listric (steepen upward). SDEM: forward 22-33, backward 25-41.
- Surface slope at 10 cm: 4-9 deg (2-D codes, Table A.7), converging to the 4.8 deg lower critical taper.
- Thrust count at 10 cm: forward 5+-2, backward 4+-2 (numerical average); 0.3-0.9 forward thrusts per cm.
- Analogue forward dips are Mohr-Coulomb or lower (numerical ones higher) [P 5.4].
Unverified: per-figure values of later thrust dips (Fig. 14/15 only as plots); exact ASPECT density-to-field
mapping (inferred from field order).
