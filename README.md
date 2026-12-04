# Introduction

Riemann2D is a 2D physics engine with zero dependencies. It is the 2D version of [Riemann](https://github.com/atlantis13579/Riemann).

## Features

* Simulation and Collision Detection for various shapes
    * Box, circle, capsule, convex polygon, and triangle mesh
    * Static BVH, dynamic fat-AABB tree, and sweep and prune
    * SAT, GJK, and EPA narrowphase

* Rigid Body Dynamics Simulation
    * Sequential impulse and active-set LCP contact solvers
    * Distance, revolute, prismatic, weld, wheel, motor, mouse, pulley, gear, and friction joints
    * Articulated ragdolls
    * Scalar CPU and SSE2/NEON linear algebra backends

* Destruction Simulation
    * Recursive polygon fracture

* Deformation Body Simulation
    * XPBD rope simulation

* Fluid Dynamics Simulation
    * Spatially hashed position-based liquid
    * SPH density kernels with position-based fluid (PBF) constraints
    * Pressure field interaction with rigid bodies

* Aerodynamics Simulation
    * MAC-grid smoke with limited MacCormack transport and multigrid pressure projection
    * Surface pressure and incident-flow drag on rigid bodies
    * Moving solid boundaries with masked pressure correction, matched normal velocity, and smoke displacement

* Continuum Media Simulation
    * Quadratic B-spline MPM with PIC/FLIP, APIC, and MLS-MPM transfers
    * Fixed-corotated snow elasticity, compression hardening, Hencky elasticity, and Drucker-Prager sand plasticity
    * CFL-limited integration, viscous stress, and moving capsule friction
    * Phase-change Material Point Method

## Examples

#### 2D Rigid Body Dynamics

https://github.com/user-attachments/assets/7e1a0d57-10d1-4537-bd5e-84f0a1c11d3b

#### 2D Articulated Dynamics

https://github.com/user-attachments/assets/3039b23a-e292-4a3c-964f-62823611fb11

#### 2D Destruction System

https://github.com/user-attachments/assets/456d7444-68ed-4055-90bc-2d71465f344b

#### 2D Fluids Simulation

https://github.com/user-attachments/assets/57ef2e4c-392b-44f1-a4d1-d514a7d80c70

#### 2D Aerodynamics Simulation

https://github.com/user-attachments/assets/a38d7009-2112-4747-b0a1-2713b3c4ea50

#### 2D Snow Simulation

https://github.com/user-attachments/assets/92aebf56-2aa9-4fdc-90dc-c521da4c65f6

#### 2D Phase Change Simulation

https://github.com/user-attachments/assets/bba6629d-8c5b-4783-939b-68dd3071e58b






