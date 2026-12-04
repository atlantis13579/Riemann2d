#include "PhaseChangeGpuSolver2D.h"

#include <cstddef>
#include <stdexcept>

namespace Riemann2D
{
    void ValidatePhaseChangeParticles2D(const std::vector<PhaseChangeParticle2D>& particles,
                                       const PhaseChangeSettings2D& settings)
    {
        static_assert(sizeof(PhaseChangeParticle2D) == 13 * sizeof(float), "Phase-change particle layout mismatch");
        static_assert(offsetof(PhaseChangeParticle2D, Enthalpy) == 12 * sizeof(float), "Phase-change enthalpy offset mismatch");
        const Vector2 minimum = settings.BoundsMinimum + 1.5f * settings.CellSize;
        const Vector2 maximum = settings.BoundsMaximum - 1.5f * settings.CellSize;
        for (const PhaseChangeParticle2D& p : particles)
        {
            const float values[] = {p.Position.X, p.Position.Y, p.Velocity.X, p.Velocity.Y,
                p.Deformation.A, p.Deformation.B, p.Deformation.C, p.Deformation.D,
                p.Affine.A, p.Affine.B, p.Affine.C, p.Affine.D, p.Enthalpy};
            for (float value : values)
            {
                if (!std::isfinite(value))
                {
                    throw std::runtime_error("Phase-change particle contains a non-finite value");
                }
            }
            if (!(p.Position >= minimum) || !(p.Position <= maximum) || p.Deformation.Determinant() <= 0)
            {
                throw std::runtime_error("Phase-change particle is outside the domain or inverted");
            }
        }
    }

#if !defined(RIEMANN2D_HAS_CUDA)
    std::unique_ptr<PhaseChangeGpuSolver2D> CreateCudaPhaseChangeSolver2D()
    {
        return {};
    }
#endif
#if !defined(_WIN32) || !defined(RIEMANN2D_HAS_DX11)
    std::unique_ptr<PhaseChangeGpuSolver2D> CreateDX11PhaseChangeSolver2D()
    {
        return {};
    }
#endif
#if !defined(RIEMANN2D_HAS_METAL)
    std::unique_ptr<PhaseChangeGpuSolver2D> CreateMetalPhaseChangeSolver2D()
    {
        return {};
    }
#endif
}
