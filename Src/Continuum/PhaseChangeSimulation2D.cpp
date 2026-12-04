#include "PhaseChangeSimulation2D.h"
#include "PhaseChangeGpuSolver2D.h"
#include "Fluid/FluidComputeBackend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace Riemann2D
{
    using Continuum::Matrix2;

    PhaseChangeSimulation2D::~PhaseChangeSimulation2D() = default;

    bool PhaseChangeSimulation2D::IsBackendAvailable(PhaseChangeBackend2D backend)
    {
        return GetOperatorAvailability(GpuOperator::PhaseChange, static_cast<FluidComputeBackend>(backend)).Available;
    }

    bool PhaseChangeSimulation2D::SetBackend(PhaseChangeBackend2D backend)
    {
        const OperatorAvailability& availability = GetOperatorAvailability(
            GpuOperator::PhaseChange, static_cast<FluidComputeBackend>(backend));
        if (!availability.Available)
        {
            BackendError = availability.Message;
            return false;
        }
        std::unique_ptr<PhaseChangeGpuSolver2D> solver;
        if (backend == PhaseChangeBackend2D::CUDA)
        {
            solver = CreateCudaPhaseChangeSolver2D();
        }
        else if (backend == PhaseChangeBackend2D::ComputeShader)
        {
            solver = CreateDX11PhaseChangeSolver2D();
        }
        else if (backend == PhaseChangeBackend2D::Metal)
        {
            solver = CreateMetalPhaseChangeSolver2D();
        }
        if (backend != PhaseChangeBackend2D::CPU && !solver)
        {
            BackendError = "Phase-change backend was not built";
            return false;
        }
        GpuSolver = std::move(solver);
        Backend = backend;
        BackendError.clear();
        return true;
    }

    namespace
    {
        template<typename Visit>
        void Stencil(Vector2 position, const PhaseChangeSettings2D& settings, int width, const Visit& visit)
        {
            const Vector2 q = (position - settings.BoundsMinimum) / settings.CellSize;
            const int bx = static_cast<int>(std::floor(q.X - 0.5f));
            const int by = static_cast<int>(std::floor(q.Y - 0.5f));
            const Vector2 fraction = q - Vector2(static_cast<float>(bx), static_cast<float>(by));
            for (int y = 0; y < 3; ++y)
            {
                for (int x = 0; x < 3; ++x)
                {
                    const float weight = Continuum::Weight(x, fraction.X) * Continuum::Weight(y, fraction.Y);
                    if (weight > 0)
                    {
                        visit(bx + x + (by + y) * width, weight,
                              (Vector2(static_cast<float>(x), static_cast<float>(y)) - fraction) * settings.CellSize);
                    }
                }
            }
        }

        bool Finite(Vector2 value)
        {
            return std::isfinite(value.X) && std::isfinite(value.Y);
        }
    }

    PhaseChangeSimulation2D::PhaseChangeSimulation2D(const PhaseChangeSettings2D& settings) : Settings(settings)
    {
        const Vector2 span = Settings.BoundsMaximum - Settings.BoundsMinimum;
        const PhaseChangeMaterial2D& material = Settings.Material;
        const float positive[] = {Settings.CellSize, material.LatentHeat, material.BulkModulus};
        for (float value : positive)
        {
            if (!std::isfinite(value) || value <= 0)
            {
                throw std::invalid_argument("Invalid phase-change scale or material parameter");
            }
        }
        const float nonnegative[] = {Settings.Gravity, Settings.SlideDistance, Settings.HeatingRate,
            Settings.RightWallHeatingRate, Settings.RightWallHeight, Settings.CoolingRate,
            Settings.FloorFriction, Settings.GroundGripDepth, material.ShearModulus, material.Viscosity,
            material.ShearRelaxation, material.ThermalDiffusivity};
        for (float value : nonnegative)
        {
            if (!std::isfinite(value) || value < 0 || value > 1.e6f)
            {
                throw std::invalid_argument("Invalid phase-change rate or stiffness");
            }
        }
        if (!Finite(Settings.BoundsMinimum) || !Finite(Settings.BoundsMaximum) || !Finite(span) ||
            !Finite(Settings.SlideDirection) ||
            !std::isfinite(Settings.Ground) || !std::isfinite(Settings.HeaterTemperature) ||
            !std::isfinite(Settings.AmbientTemperature) || !std::isfinite(material.MeltingPoint) ||
            !std::isfinite(Settings.CoolingLiquidFraction) || Settings.CoolingLiquidFraction <= 0 ||
            Settings.CoolingLiquidFraction > 1 ||
            span.X / Settings.CellSize < 6 || span.Y / Settings.CellSize < 6 ||
            static_cast<double>(span.X / Settings.CellSize + 2) * (span.Y / Settings.CellSize + 2) > 2000000 ||
            Settings.Ground + 0.25f * Settings.CellSize < Settings.BoundsMinimum.Y + 1.5f * Settings.CellSize ||
            Settings.Ground + 0.25f * Settings.CellSize > Settings.BoundsMaximum.Y - 2 * Settings.CellSize ||
            Settings.MaximumSubsteps < 1 || Settings.MaximumSubsteps > 10000 || material.BulkModulus > 1.e6f)
        {
            throw std::invalid_argument("Invalid phase-change domain or thermal settings");
        }
        Width = static_cast<int>(std::ceil(span.X / Settings.CellSize)) + 1;
        Height = static_cast<int>(std::ceil(span.Y / Settings.CellSize)) + 1;
        Grid.resize(static_cast<std::size_t>(Width) * Height);
    }

    void PhaseChangeSimulation2D::Clear()
    {
        Particles.clear();
        for (int index : ActiveNodes)
        {
            Grid[index] = GridNode();
        }
        ActiveNodes.clear();
        Statistics = {};
        Phase = PhaseChangePhase2D::Falling;
        RestTime = 0;
        SlideProgress = 0;
        SlideSpeed = 0;
        GroundContactStarted = false;
        BackendError.clear();
    }

    bool PhaseChangeSimulation2D::Initialize(const std::vector<Vector2>& positions, float enthalpy, PhaseChangePhase2D phase)
    {
        if (positions.empty() || positions.size() > 1000000 || !std::isfinite(enthalpy))
        {
            return false;
        }
        return Initialize(positions, std::vector<float>(positions.size(), enthalpy), phase);
    }

    bool PhaseChangeSimulation2D::Initialize(const std::vector<Vector2>& positions,
                                             const std::vector<float>& enthalpies, PhaseChangePhase2D phase)
    {
        const Vector2 minimum = Settings.BoundsMinimum + 1.5f * Settings.CellSize;
        const Vector2 maximum = Settings.BoundsMaximum - 1.5f * Settings.CellSize;
        if (positions.empty() || positions.size() > 1000000 || enthalpies.size() != positions.size() ||
            phase < PhaseChangePhase2D::Falling || phase > PhaseChangePhase2D::Sliding ||
            (phase == PhaseChangePhase2D::Sliding && (Settings.Gravity <= 0 || Settings.SlideDistance <= 0 ||
                Settings.SlideDirection.Y >= 0 ||
                std::abs(Settings.SlideDirection.SquareLength() - 1) > 0.001f)))
        {
            return false;
        }
        for (std::size_t index = 0; index < positions.size(); ++index)
        {
            const Vector2 position = positions[index];
            if (!Finite(position) || !(position >= minimum) || !(position <= maximum) ||
                position.Y < Settings.Ground + 0.25f * Settings.CellSize || !std::isfinite(enthalpies[index]))
            {
                return false;
            }
        }
        Clear();
        Particles.reserve(positions.size());
        for (std::size_t index = 0; index < positions.size(); ++index)
        {
            PhaseChangeParticle2D particle;
            particle.Position = positions[index];
            particle.Enthalpy = enthalpies[index];
            Particles.push_back(particle);
        }
        Phase = phase;
        GatherStatistics();
        return true;
    }

    void PhaseChangeSimulation2D::SetPhase(PhaseChangePhase2D phase)
    {
        // Free fall is only entered by initialization, when all velocities are equal.
        if (phase < PhaseChangePhase2D::Heating || phase > PhaseChangePhase2D::Settled)
        {
            return;
        }
        Phase = phase;
        RestTime = 0;
        Statistics.PendingTime = 0;
    }

    void PhaseChangeSimulation2D::Step(float deltaTime)
    {
        if (!std::isfinite(deltaTime) || deltaTime <= 0 || Particles.empty() || IsSettled())
        {
            return;
        }
        Statistics.PendingTime += deltaTime;
        Statistics.Substeps = 0;
        const PhaseChangeMaterial2D& material = Settings.Material;
        const float dx = Settings.CellSize;
        const float diffusionStep = material.ThermalDiffusivity > 0 ?
            0.2f * dx * dx / material.ThermalDiffusivity : 1;
        const float viscousStep = material.Viscosity > 0 ? 0.1f * dx * dx / material.Viscosity : 1;
        const float thermalStep = 0.2f / std::max(1.0f, std::max(Settings.HeatingRate, 3 * Settings.CoolingRate));
        while (Statistics.PendingTime > 1.e-9 && Statistics.Substeps < Settings.MaximumSubsteps && !IsSettled())
        {
            // Account for stretched solids as well as advective, viscous and thermal limits.
            float stretch = 1;
            for (const PhaseChangeParticle2D& particle : Particles)
            {
                const Matrix2& f = particle.Deformation;
                stretch = std::max(stretch, f.A * f.A + f.B * f.B + f.C * f.C + f.D * f.D);
            }
            const float waveSpeed = std::sqrt((material.BulkModulus + 2 * material.ShearModulus) * stretch);
            const float cflStep = 0.3f * dx / std::max(1.0f, waveSpeed + Statistics.MaximumSpeed);
            const float limit = std::min({0.0025f, cflStep, diffusionStep, viscousStep, thermalStep});
            const float dt = static_cast<float>(std::min(Statistics.PendingTime, static_cast<double>(limit)));
            Substep(dt);
            Statistics.PendingTime = std::max(0.0, Statistics.PendingTime - dt);
            Statistics.SimulatedTime += dt;
            ++Statistics.Substeps;
        }
        if (IsSettled())
        {
            Statistics.PendingTime = 0;
        }
    }

    float PhaseChangeSimulation2D::AdvanceSlide(float dt)
    {
        const float acceleration = -Settings.Gravity * Settings.SlideDirection.Y;
        const float remaining = Settings.SlideDistance - SlideProgress;
        const float travel = SlideSpeed * dt + 0.5f * acceleration * dt * dt;
        if (travel < remaining)
        {
            SlideProgress += travel;
            SlideSpeed += acceleration * dt;
            for (PhaseChangeParticle2D& particle : Particles)
            {
                particle.Position += Settings.SlideDirection * travel;
                particle.Velocity = Settings.SlideDirection * SlideSpeed;
            }
            return 0;
        }
        const float edgeSpeed = std::sqrt(SlideSpeed * SlideSpeed + 2 * acceleration * remaining);
        const float timeToEdge = 2 * remaining / (SlideSpeed + edgeSpeed);
        SlideProgress = Settings.SlideDistance;
        SlideSpeed = edgeSpeed;
        for (PhaseChangeParticle2D& particle : Particles)
        {
            particle.Position += Settings.SlideDirection * remaining;
            particle.Velocity = Settings.SlideDirection * edgeSpeed;
        }
        Phase = PhaseChangePhase2D::Falling;
        return std::max(0.0f, dt - timeToEdge);
    }

    float PhaseChangeSimulation2D::AdvanceFall(float dt)
    {
        float bottom = Particles.front().Position.Y;
        float left = Particles.front().Position.X;
        float right = left;
        for (const PhaseChangeParticle2D& particle : Particles)
        {
            bottom = std::min(bottom, particle.Position.Y);
            left = std::min(left, particle.Position.X);
            right = std::max(right, particle.Position.X);
        }
        const float floor = Settings.Ground + 0.25f * Settings.CellSize;
        const float gap = std::max(0.0f, bottom - floor);
        const float speed = -Particles.front().Velocity.Y;
        const float travel = dt * (speed + 0.5f * Settings.Gravity * dt);
        const bool hitsFloor = travel >= gap;
        const float timeToHit = hitsFloor && gap > 0 ? 2 * gap /
            (speed + std::sqrt(speed * speed + 2 * Settings.Gravity * gap)) : 0;
        const float duration = hitsFloor ? timeToHit : dt;
        const float horizontal = Particles.front().Velocity.X * duration;
        const float boundedHorizontal = std::clamp(horizontal,
            Settings.BoundsMinimum.X + 1.5f * Settings.CellSize - left,
            Settings.BoundsMaximum.X - 1.5f * Settings.CellSize - right);
        const bool hitsWall = boundedHorizontal != horizontal;
        if (!hitsFloor)
        {
            for (PhaseChangeParticle2D& particle : Particles)
            {
                particle.Position.X += boundedHorizontal;
                particle.Position.Y -= travel;
                if (hitsWall)
                {
                    particle.Velocity.X = 0;
                }
                particle.Velocity.Y -= Settings.Gravity * dt;
            }
            return 0;
        }
        for (PhaseChangeParticle2D& particle : Particles)
        {
            particle.Position.X += boundedHorizontal;
            particle.Position.Y -= gap;
            if (hitsWall || Settings.InelasticGroundContact)
            {
                particle.Velocity.X = 0;
            }
            particle.Velocity.Y = 0;
            if (Settings.HeatingRate > 0 && Settings.HeaterTemperature > Settings.Material.MeltingPoint)
            {
                // Match the 3D impact heat pulse: soften the contact tip before the grid solve.
                const float depth = std::max(0.0f, particle.Position.Y - floor);
                const float contactHeat = std::exp(-depth / 0.10f);
                const float contactEnthalpy = Settings.Material.MeltingPoint + 0.55f * Settings.Material.LatentHeat;
                particle.Enthalpy += contactHeat * std::max(0.0f, contactEnthalpy - particle.Enthalpy);
            }
        }
        Phase = PhaseChangePhase2D::Heating;
        return std::max(0.0f, dt - timeToHit);
    }

    void PhaseChangeSimulation2D::Substep(float dt)
    {
        if (Phase == PhaseChangePhase2D::Sliding)
        {
            dt = AdvanceSlide(dt);
            if (dt <= 0)
            {
                GatherStatistics();
                return;
            }
        }
        if (Phase == PhaseChangePhase2D::Falling)
        {
            dt = AdvanceFall(dt);
            if (dt <= 0)
            {
                GatherStatistics();
                return;
            }
        }
        const float dx = Settings.CellSize;
        const float inverseSquare = 1 / (dx * dx);
        const PhaseChangeMaterial2D& material = Settings.Material;
        if (GpuSolver)
        {
            if (GpuSolver->Step(Settings, Phase, dt, Particles, BackendError))
            {
                ApplyGroundContact(dt);
                ApplyRightWallHeating(dt);
                UpdatePhase(dt);
                return;
            }
            // Device work is transactional; retry the unchanged particles on the CPU.
            GpuSolver.reset();
            Backend = PhaseChangeBackend2D::CPU;
        }
        for (int index : ActiveNodes)
        {
            Grid[index] = GridNode();
        }
        ActiveNodes.clear();
        for (const PhaseChangeParticle2D& particle : Particles)
        {
            const Matrix2 stress = material.Stress(particle.Deformation, particle.Affine, particle.Enthalpy);
            const Matrix2 momentum = particle.Affine - stress * (4 * dt * inverseSquare);
            Stencil(particle.Position, Settings, Width, [&](int index, float weight, Vector2 offset)
            {
                GridNode& node = Grid[index];
                if (node.Mass == 0)
                {
                    ActiveNodes.push_back(index);
                }
                node.Mass += weight;
                node.Enthalpy += weight * particle.Enthalpy;
                node.Velocity += (particle.Velocity + Vector2(momentum.X(offset.X, offset.Y),
                    momentum.Y(offset.X, offset.Y))) * weight;
            });
        }
        for (int index : ActiveNodes)
        {
            GridNode& node = Grid[index];
            node.Velocity /= node.Mass;
            node.Enthalpy /= node.Mass;
        }
        for (int index : ActiveNodes)
        {
            GridNode& node = Grid[index];
            const float temperature = material.Temperature(node.Enthalpy);
            const int x = index % Width;
            const int y = index / Width;
            const int neighbors[] = {x + 1 < Width ? index + 1 : index, y + 1 < Height ? index + Width : index};
            for (int next : neighbors)
            {
                GridNode& other = Grid[next];
                if (other.Mass > 0)
                {
                    const float heat = dt * material.ThermalDiffusivity * inverseSquare *
                        std::min(node.Mass, other.Mass) * (material.Temperature(other.Enthalpy) - temperature);
                    node.Heat += heat;
                    other.Heat -= heat;
                }
            }
            const float height = std::max(0.0f, Settings.BoundsMinimum.Y + y * dx - Settings.Ground);
            if (Phase == PhaseChangePhase2D::Heating)
            {
                node.Heat += dt * node.Mass * Settings.HeatingRate * std::exp(-height / 0.48f) *
                    (Settings.HeaterTemperature - temperature);
            }
            else if (Phase == PhaseChangePhase2D::Cooling)
            {
                node.Heat += dt * node.Mass * Settings.CoolingRate * (1 + 1.63636f * std::exp(-height / 0.15f)) *
                    (Settings.AmbientTemperature - temperature);
            }
            node.Velocity.Y -= Settings.Gravity * dt;
            if (height <= 0.6f * dx)
            {
                node.Velocity.Y = std::max(0.0f, node.Velocity.Y);
                node.Velocity.X *= std::exp(-dt * Settings.FloorFriction);
            }
            if ((x < 2 && node.Velocity.X < 0) || (x >= Width - 2 && node.Velocity.X > 0))
            {
                node.Velocity.X = 0;
            }
            if (y >= Height - 2 && node.Velocity.Y > 0)
            {
                node.Velocity.Y = 0;
            }
        }
        for (PhaseChangeParticle2D& particle : Particles)
        {
            Vector2 velocity;
            Matrix2 affine;
            float heat = 0;
            float minimumHeat = std::numeric_limits<float>::max();
            float maximumHeat = std::numeric_limits<float>::lowest();
            Stencil(particle.Position, Settings, Width, [&](int index, float weight, Vector2 offset)
            {
                const GridNode& node = Grid[index];
                velocity += node.Velocity * weight;
                affine = affine + Matrix2(node.Velocity.X * offset.X, node.Velocity.X * offset.Y,
                    node.Velocity.Y * offset.X, node.Velocity.Y * offset.Y) * (4 * inverseSquare * weight);
                const float delta = node.Heat / node.Mass;
                heat += weight * delta;
                minimumHeat = std::min(minimumHeat, node.Enthalpy + delta);
                maximumHeat = std::max(maximumHeat, node.Enthalpy + delta);
            });
            // Limited FLIP heat transfer preserves sharp thermal fronts without creating extrema.
            particle.Enthalpy = std::clamp(particle.Enthalpy + heat, minimumHeat, maximumHeat);
            particle.Velocity = velocity;
            particle.Affine = affine;
            particle.Deformation = material.Relax((Matrix2::Identity() + affine * dt) * particle.Deformation,
                                                  particle.Enthalpy, dt);
            particle.Position += velocity * dt;
            const Vector2 minimum = Settings.BoundsMinimum + 1.5f * dx;
            const Vector2 maximum = Settings.BoundsMaximum - 1.5f * dx;
            for (int axis = 0; axis < 2; ++axis)
            {
                const float lower = axis == 1 ? std::max(minimum.Y, Settings.Ground + 0.25f * dx) : minimum.X;
                const float bounded = std::clamp(particle.Position[axis], lower, maximum[axis]);
                if (bounded != particle.Position[axis])
                {
                    particle.Position[axis] = bounded;
                    particle.Velocity[axis] = 0;
                }
            }
        }
        ApplyGroundContact(dt);
        ApplyRightWallHeating(dt);
        UpdatePhase(dt);
    }

    void PhaseChangeSimulation2D::ApplyGroundContact(float dt)
    {
        if (!Settings.InelasticGroundContact)
        {
            return;
        }
        const float floor = Settings.Ground + 0.25f * Settings.CellSize;
        if (!GroundContactStarted)
        {
            for (const PhaseChangeParticle2D& particle : Particles)
            {
                if (particle.Position.Y <= floor + 0.5f * Settings.CellSize)
                {
                    GroundContactStarted = true;
                    break;
                }
            }
            if (GroundContactStarted && Phase == PhaseChangePhase2D::Heating)
            {
                const float contactEnthalpy = Settings.Material.MeltingPoint + 0.55f * Settings.Material.LatentHeat;
                for (PhaseChangeParticle2D& particle : Particles)
                {
                    const float depth = std::max(0.0f, particle.Position.Y - floor);
                    const float target = particle.Enthalpy + std::exp(-depth / 0.10f) *
                        std::max(0.0f, contactEnthalpy - particle.Enthalpy);
                    particle.Enthalpy = std::max(particle.Enthalpy, target);
                }
            }
        }
        if (GroundContactStarted)
        {
            // Dissipate the upward impact impulse without interrupting downward flow.
            const float minX = Settings.BoundsMinimum.X + 1.5f * Settings.CellSize;
            const float maxX = Settings.BoundsMaximum.X - 1.5f * Settings.CellSize;
            for (PhaseChangeParticle2D& particle : Particles)
            {
                if (particle.Velocity.Y > 0)
                {
                    particle.Position.Y = std::max(floor, particle.Position.Y - particle.Velocity.Y * dt);
                    particle.Velocity.Y = 0;
                    particle.Affine.C = 0;
                    particle.Affine.D = 0;
                }
                if (Settings.GroundGripDepth > 0)
                {
                    // Keep the melted contact layer from sliding across the floor.
                    const float depth = std::max(0.0f, particle.Position.Y - floor);
                    const float grip = std::clamp(1 - depth / Settings.GroundGripDepth, 0.0f, 1.0f) *
                        Settings.Material.LiquidFraction(particle.Enthalpy);
                    if (grip > 0)
                    {
                        particle.Position.X = std::clamp(particle.Position.X - particle.Velocity.X * dt * grip,
                                                         minX, maxX);
                        particle.Velocity.X *= 1 - grip;
                        particle.Affine.A *= 1 - grip;
                        particle.Affine.B *= 1 - grip;
                    }
                }
            }
        }
    }

    void PhaseChangeSimulation2D::ApplyRightWallHeating(float dt)
    {
        if (Phase != PhaseChangePhase2D::Heating || Settings.RightWallHeatingRate <= 0)
        {
            return;
        }
        const float wall = Settings.BoundsMaximum.X - 1.5f * Settings.CellSize;
        const float top = Settings.Ground + Settings.RightWallHeight;
        for (PhaseChangeParticle2D& particle : Particles)
        {
            if (particle.Position.Y > top)
            {
                continue;
            }
            const float distance = std::max(0.0f, wall - particle.Position.X);
            const float temperature = Settings.Material.Temperature(particle.Enthalpy);
            particle.Enthalpy += dt * Settings.RightWallHeatingRate * std::exp(-distance / 0.28f) *
                (Settings.HeaterTemperature - temperature);
        }
    }

    void PhaseChangeSimulation2D::UpdatePhase(float dt)
    {
        GatherStatistics();
        if (Settings.AutomaticCycle && Phase == PhaseChangePhase2D::Heating &&
            Statistics.LiquidFraction >= Settings.CoolingLiquidFraction)
        {
            Phase = PhaseChangePhase2D::Cooling;
        }
        else if (Settings.AutomaticCycle && Phase == PhaseChangePhase2D::Cooling)
        {
            RestTime = Statistics.LiquidFraction == 0 && Statistics.MaximumSpeed < 0.03f ? RestTime + dt : 0;
            if (RestTime >= 0.35f)
            {
                Phase = PhaseChangePhase2D::Settled;
            }
        }
    }

    void PhaseChangeSimulation2D::GatherStatistics()
    {
        Statistics.LiquidFraction = 0;
        Statistics.MaximumSpeed = 0;
        Statistics.TotalEnthalpy = 0;
        for (const PhaseChangeParticle2D& particle : Particles)
        {
            Statistics.LiquidFraction += Settings.Material.LiquidFraction(particle.Enthalpy);
            Statistics.MaximumSpeed = std::max(Statistics.MaximumSpeed, particle.Velocity.Length());
            Statistics.TotalEnthalpy += particle.Enthalpy;
        }
        if (!Particles.empty())
        {
            Statistics.LiquidFraction /= static_cast<float>(Particles.size());
        }
        const double spacing = 0.625 * Settings.CellSize;
        Statistics.TotalEnthalpy *= spacing * spacing;
    }
}
