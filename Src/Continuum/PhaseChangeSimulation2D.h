#pragma once

#include "Continuum/MpmMaterial2D.h"
#include "Maths/Vector2.h"

#include <memory>
#include <string>
#include <vector>

namespace Riemann2D
{
    struct PhaseChangeMaterial2D
    {
        // Specific heat is one in the nondimensional enthalpy model.
        float MeltingPoint = 0.43f;
        float LatentHeat = 0.55f;
        float ShearModulus = 220;
        float BulkModulus = 350;
        float Viscosity = 0.022f;
        float ShearRelaxation = 90;
        float ThermalDiffusivity = 0.01152f;

        R2_MPM_HD float LiquidFraction(float enthalpy) const;
        R2_MPM_HD float Temperature(float enthalpy) const;
        R2_MPM_HD Continuum::Matrix2 Stress(const Continuum::Matrix2& deformation,
                                 const Continuum::Matrix2& affine, float enthalpy) const;
        R2_MPM_HD Continuum::Matrix2 Relax(const Continuum::Matrix2& deformation, float enthalpy, float dt) const;
    };

    R2_MPM_HD inline float PhaseChangeMaterial2D::LiquidFraction(float enthalpy) const
    {
        return Continuum::Limit((enthalpy - MeltingPoint) / LatentHeat, 0.0f, 1.0f);
    }

    R2_MPM_HD inline float PhaseChangeMaterial2D::Temperature(float enthalpy) const
    {
        return enthalpy - LatentHeat * LiquidFraction(enthalpy);
    }

    R2_MPM_HD inline Continuum::Matrix2 PhaseChangeMaterial2D::Stress(const Continuum::Matrix2& deformation, const Continuum::Matrix2& affine, float enthalpy) const
    {
        const float solid = 1 - LiquidFraction(enthalpy);
        const Continuum::Matrix2 b = deformation * deformation.Transpose();
        const Continuum::Matrix2 identity = Continuum::Matrix2::Identity();
        // The deviatoric trace and volumetric determinant are two-dimensional.
        return (b - identity * (0.5f * (b.A + b.D))) * (ShearModulus * solid * solid)
            + identity * (BulkModulus * (deformation.Determinant() - 1))
            + (affine + affine.Transpose()) * Viscosity;
    }

    R2_MPM_HD inline Continuum::Matrix2 PhaseChangeMaterial2D::Relax(const Continuum::Matrix2& deformation, float enthalpy, float dt) const
    {
        const float liquid = LiquidFraction(enthalpy);
        if (liquid <= 0)
        {
            return deformation;
        }
        const float dilation = sqrtf(fmaxf(1.e-6f, deformation.Determinant()));
        const float relax = -expm1f(-ShearRelaxation * liquid * dt);
        const Continuum::Svd2 svd = Continuum::Decompose(deformation);
        const float x = svd.X * (1 - relax) + dilation * relax;
        const float y = svd.Y * (1 - relax) + dilation * relax;
        const float correction = dilation / sqrtf(x * y);
        // Preserve area while removing liquid shear; cooling keeps the new reference shape.
        return svd.U * Continuum::Matrix2(x * correction, 0, 0, y * correction) * svd.V.Transpose();
    }

    enum class PhaseChangePhase2D { Falling, Heating, Cooling, Settled, Sliding };
    enum class PhaseChangeBackend2D { CPU, CUDA, ComputeShader, Metal };

    struct PhaseChangeParticle2D
    {
        Vector2 Position;
        Vector2 Velocity;
        Continuum::Matrix2 Deformation = Continuum::Matrix2::Identity();
        Continuum::Matrix2 Affine;
        float Enthalpy = 0.18f;
    };

    struct PhaseChangeSettings2D
    {
        Vector2 BoundsMinimum{-2.2f, -0.16f};
        Vector2 BoundsMaximum{2.2f, 3.2f};
        float Ground = 0;
        float CellSize = 0.08f;
        float Gravity = 9.81f;
        Vector2 SlideDirection{0, 0};
        float SlideDistance = 0;
        float HeatingRate = 0.78f;
        float RightWallHeatingRate = 0;
        float RightWallHeight = 0;
        float HeaterTemperature = 1.65f;
        float CoolingRate = 1.1f;
        float CoolingLiquidFraction = 0.70f;
        float AmbientTemperature = 0.12f;
        float FloorFriction = 18;
        float GroundGripDepth = 0;
        bool InelasticGroundContact = false;
        bool AutomaticCycle = true;
        int MaximumSubsteps = 128;
        PhaseChangeMaterial2D Material;
    };

    struct PhaseChangeStatistics2D
    {
        float LiquidFraction = 0;
        float MaximumSpeed = 0;
        double TotalEnthalpy = 0;
        double SimulatedTime = 0;
        double PendingTime = 0;
        int Substeps = 0;
    };

    class PhaseChangeGpuSolver2D;

    class PhaseChangeSimulation2D
    {
    public:
        explicit PhaseChangeSimulation2D(const PhaseChangeSettings2D& settings = {});
        ~PhaseChangeSimulation2D();
        PhaseChangeSimulation2D(const PhaseChangeSimulation2D&) = delete;
        PhaseChangeSimulation2D& operator=(const PhaseChangeSimulation2D&) = delete;
        // All particles represent equal rest area, (0.625 * CellSize)^2, at unit density.
        bool Initialize(const std::vector<Vector2>& positions, float enthalpy = 0.18f,
                        PhaseChangePhase2D phase = PhaseChangePhase2D::Falling);
        bool Initialize(const std::vector<Vector2>& positions, const std::vector<float>& enthalpies,
                        PhaseChangePhase2D phase = PhaseChangePhase2D::Falling);
        void Clear();
        void Step(float deltaTime);
        void SetPhase(PhaseChangePhase2D phase);
        bool SetBackend(PhaseChangeBackend2D backend);
        static bool IsBackendAvailable(PhaseChangeBackend2D backend);
        PhaseChangeBackend2D GetBackend() const { return Backend; }
        const std::string& GetBackendError() const { return BackendError; }
        const PhaseChangeSettings2D& GetSettings() const { return Settings; }
        const std::vector<PhaseChangeParticle2D>& GetParticles() const { return Particles; }
        const PhaseChangeStatistics2D& GetStatistics() const { return Statistics; }
        PhaseChangePhase2D GetPhase() const { return Phase; }
        bool IsSettled() const { return Phase == PhaseChangePhase2D::Settled; }

    private:
        struct GridNode
        {
            Vector2 Velocity;
            float Mass = 0;
            float Enthalpy = 0;
            float Heat = 0;
        };

        PhaseChangeSettings2D Settings;
        PhaseChangeStatistics2D Statistics;
        std::vector<PhaseChangeParticle2D> Particles;
        std::vector<GridNode> Grid;
        std::vector<int> ActiveNodes;
        int Width = 0;
        int Height = 0;
        PhaseChangePhase2D Phase = PhaseChangePhase2D::Falling;
        float RestTime = 0;
        float SlideProgress = 0;
        float SlideSpeed = 0;
        bool GroundContactStarted = false;
        PhaseChangeBackend2D Backend = PhaseChangeBackend2D::CPU;
        std::unique_ptr<PhaseChangeGpuSolver2D> GpuSolver;
        std::string BackendError;

        float AdvanceSlide(float dt);
        float AdvanceFall(float dt);
        void Substep(float dt);
        void UpdatePhase(float dt);
        void ApplyGroundContact(float dt);
        void ApplyRightWallHeating(float dt);
        void GatherStatistics();
    };
}
