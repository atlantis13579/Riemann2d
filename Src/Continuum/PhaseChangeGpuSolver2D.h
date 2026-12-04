#pragma once

#include "PhaseChangeSimulation2D.h"

namespace Riemann2D
{
    class PhaseChangeGpuSolver2D
    {
    public:
        virtual ~PhaseChangeGpuSolver2D() = default;
        // Failure must leave host particles untouched so the CPU can retry the substep.
        virtual bool Step(const PhaseChangeSettings2D& settings, PhaseChangePhase2D phase, float dt,
                          std::vector<PhaseChangeParticle2D>& particles, std::string& error) = 0;
    };

    void ValidatePhaseChangeParticles2D(const std::vector<PhaseChangeParticle2D>& particles,
                                       const PhaseChangeSettings2D& settings);
    std::unique_ptr<PhaseChangeGpuSolver2D> CreateCudaPhaseChangeSolver2D();
    std::unique_ptr<PhaseChangeGpuSolver2D> CreateDX11PhaseChangeSolver2D();
    std::unique_ptr<PhaseChangeGpuSolver2D> CreateMetalPhaseChangeSolver2D();

    template<typename Constants>
    void FillPhaseChangeConstants2D(Constants& p, const PhaseChangeSettings2D& s,
                                   PhaseChangePhase2D phase, float dt, int count, int width, int height)
    {
        p.Integer(0, count);
        p.Integer(1, width);
        p.Integer(2, height);
        p.Integer(3, static_cast<int>(phase));
        p.Float(4, s.BoundsMinimum.X);
        p.Float(5, s.BoundsMinimum.Y);
        p.Float(6, s.BoundsMaximum.X);
        p.Float(7, s.BoundsMaximum.Y);
        p.Float(8, s.CellSize);
        p.Float(9, dt);
        p.Float(10, s.Ground);
        p.Float(11, s.Gravity);
        p.Float(12, s.Material.MeltingPoint);
        p.Float(13, s.Material.LatentHeat);
        p.Float(14, s.Material.ShearModulus);
        p.Float(15, s.Material.BulkModulus);
        p.Float(16, s.Material.Viscosity);
        p.Float(17, s.Material.ShearRelaxation);
        p.Float(18, s.Material.ThermalDiffusivity);
        p.Float(19, s.HeatingRate);
        p.Float(20, s.HeaterTemperature);
        p.Float(21, s.CoolingRate);
        p.Float(22, s.AmbientTemperature);
        p.Float(23, s.FloorFriction);
    }
}
