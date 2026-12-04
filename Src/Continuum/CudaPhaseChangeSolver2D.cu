#include "PhaseChangeGpuSolver2D.h"
#include "Fluid/CudaCommon.cuh"
#include "Fluid/FluidComputeBackend.h"

namespace Riemann2D
{
    namespace
    {
        using Continuum::Matrix2;
        using Cuda::Float2;
        struct Node
        {
            float X, Y, Mass, Enthalpy, Heat;
        };

        __global__ void Prepare(const PhaseChangeParticle2D* particles, Matrix2* momentum, int* heads, int* next,
                                int count, int width, float dt, PhaseChangeSettings2D settings)
        {
            const int id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id >= count)
            {
                return;
            }
            const PhaseChangeParticle2D& p = particles[id];
            const float dx = settings.CellSize;
            momentum[id] = p.Affine - settings.Material.Stress(p.Deformation, p.Affine, p.Enthalpy) * (4 * dt / (dx * dx));
            const int x = static_cast<int>(floorf((p.Position.X - settings.BoundsMinimum.X) / dx - 0.5f));
            const int y = static_cast<int>(floorf((p.Position.Y - settings.BoundsMinimum.Y) / dx - 0.5f));
            next[id] = atomicExch(heads + x + y * width, id);
        }

        __global__ void Order(int* heads, int* next, int cells)
        {
            const int id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id >= cells)
            {
                return;
            }
            int current = heads[id], sorted = -1;
            while (current >= 0)
            {
                const int following = next[current];
                int previous = -1, cursor = sorted;
                while (cursor >= 0 && cursor < current)
                {
                    previous = cursor;
                    cursor = next[cursor];
                }
                next[current] = cursor;
                if (previous < 0)
                {
                    sorted = current;
                }
                else
                {
                    next[previous] = current;
                }
                current = following;
            }
            heads[id] = sorted;
        }

        __global__ void TransferGrid(const PhaseChangeParticle2D* particles, const Matrix2* momentum,
                                     const int* heads, const int* next, Node* nodes, int width, int height,
                                     float dt, PhaseChangeSettings2D settings)
        {
            const int id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id >= width * height)
            {
                return;
            }
            const int x = id % width, y = id / width;
            const float dx = settings.CellSize;
            Node node{};
            for (int by = max(0, y - 2); by <= y; ++by)
            {
                for (int bx = max(0, x - 2); bx <= x; ++bx)
                {
                    for (int index = heads[bx + by * width]; index >= 0; index = next[index])
                    {
                        const PhaseChangeParticle2D& p = particles[index];
                        const float fx = (p.Position.X - settings.BoundsMinimum.X) / dx - bx;
                        const float fy = (p.Position.Y - settings.BoundsMinimum.Y) / dx - by;
                        const float weight = Continuum::Weight(x - bx, fx) * Continuum::Weight(y - by, fy);
                        const Float2 offset{(x - bx - fx) * dx, (y - by - fy) * dx};
                        node.Mass += weight;
                        node.Enthalpy += weight * p.Enthalpy;
                        node.X += weight * (p.Velocity.X + momentum[index].X(offset.X, offset.Y));
                        node.Y += weight * (p.Velocity.Y + momentum[index].Y(offset.X, offset.Y));
                    }
                }
            }
            if (node.Mass > 0)
            {
                node.X /= node.Mass;
                node.Y = node.Y / node.Mass - settings.Gravity * dt;
                node.Enthalpy /= node.Mass;
                const float elevation = fmaxf(0, settings.BoundsMinimum.Y + y * dx - settings.Ground);
                if (elevation <= 0.6f * dx)
                {
                    node.Y = fmaxf(0, node.Y);
                    node.X *= expf(-dt * settings.FloorFriction);
                }
                if ((x < 2 && node.X < 0) || (x >= width - 2 && node.X > 0))
                {
                    node.X = 0;
                }
                if (y >= height - 2 && node.Y > 0)
                {
                    node.Y = 0;
                }
            }
            nodes[id] = node;
        }

        __global__ void HeatGrid(Node* nodes, int width, int height, float dt,
                                 PhaseChangePhase2D phase, PhaseChangeSettings2D settings)
        {
            const int id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id >= width * height || nodes[id].Mass <= 0)
            {
                return;
            }
            const int x = id % width, y = id / width;
            const float dx = settings.CellSize;
            const float mass = nodes[id].Mass;
            const float temperature = settings.Material.Temperature(nodes[id].Enthalpy);
            float heat = 0;
            for (int direction = 0; direction < 4; ++direction)
            {
                const int nx = x + (direction == 0 ? -1 : direction == 1 ? 1 : 0);
                const int ny = y + (direction == 2 ? -1 : direction == 3 ? 1 : 0);
                if (nx >= 0 && nx < width && ny >= 0 && ny < height)
                {
                    const Node& other = nodes[nx + ny * width];
                    heat += dt * settings.Material.ThermalDiffusivity / (dx * dx) * fminf(mass, other.Mass) *
                        (settings.Material.Temperature(other.Enthalpy) - temperature);
                }
            }
            const float elevation = fmaxf(0, settings.BoundsMinimum.Y + y * dx - settings.Ground);
            if (phase == PhaseChangePhase2D::Heating)
            {
                heat += dt * mass * settings.HeatingRate * expf(-elevation / 0.48f) *
                    (settings.HeaterTemperature - temperature);
            }
            else if (phase == PhaseChangePhase2D::Cooling)
            {
                heat += dt * mass * settings.CoolingRate * (1 + 1.63636f * expf(-elevation / 0.15f)) *
                    (settings.AmbientTemperature - temperature);
            }
            nodes[id].Heat = heat;
        }

        __global__ void TransferParticles(PhaseChangeParticle2D* particles, const Node* nodes,
                                          int count, int width, float dt, PhaseChangeSettings2D settings)
        {
            const int id = blockIdx.x * blockDim.x + threadIdx.x;
            if (id >= count)
            {
                return;
            }
            PhaseChangeParticle2D& p = particles[id];
            const float dx = settings.CellSize;
            const float qx = (p.Position.X - settings.BoundsMinimum.X) / dx;
            const float qy = (p.Position.Y - settings.BoundsMinimum.Y) / dx;
            const int bx = static_cast<int>(floorf(qx - 0.5f)), by = static_cast<int>(floorf(qy - 0.5f));
            const float fx = qx - bx, fy = qy - by;
            Float2 velocity{0, 0};
            Matrix2 affine;
            float heat = 0, minimumHeat = 3.402823e38f, maximumHeat = -3.402823e38f;
            for (int y = 0; y < 3; ++y)
            {
                for (int x = 0; x < 3; ++x)
                {
                    const float weight = Continuum::Weight(x, fx) * Continuum::Weight(y, fy);
                    const Node& node = nodes[bx + x + (by + y) * width];
                    if (weight > 0 && node.Mass > 0)
                    {
                        const Float2 offset{(x - fx) * dx, (y - fy) * dx};
                        velocity = velocity + weight * Float2{node.X, node.Y};
                        affine = affine + Matrix2(node.X * offset.X, node.X * offset.Y,
                            node.Y * offset.X, node.Y * offset.Y) * (4 * weight / (dx * dx));
                        const float delta = node.Heat / node.Mass;
                        heat += weight * delta;
                        minimumHeat = fminf(minimumHeat, node.Enthalpy + delta);
                        maximumHeat = fmaxf(maximumHeat, node.Enthalpy + delta);
                    }
                }
            }
            p.Enthalpy = Cuda::Clamp(p.Enthalpy + heat, minimumHeat, maximumHeat);
            p.Affine = affine;
            p.Deformation = settings.Material.Relax((Matrix2::Identity() + affine * dt) * p.Deformation, p.Enthalpy, dt);
            const float x = p.Position.X + velocity.X * dt, y = p.Position.Y + velocity.Y * dt;
            p.Position.X = Cuda::Clamp(x, settings.BoundsMinimum.X + 1.5f * dx, settings.BoundsMaximum.X - 1.5f * dx);
            p.Position.Y = Cuda::Clamp(y, fmaxf(settings.BoundsMinimum.Y + 1.5f * dx, settings.Ground + 0.25f * dx),
                                      settings.BoundsMaximum.Y - 1.5f * dx);
            p.Velocity.X = p.Position.X == x ? velocity.X : 0;
            p.Velocity.Y = p.Position.Y == y ? velocity.Y : 0;
        }

        class CudaPhaseChangeSolver2D final : public PhaseChangeGpuSolver2D
        {
            Cuda::Stream Queue;
            Cuda::Buffer<PhaseChangeParticle2D> Particles;
            Cuda::Buffer<Matrix2> Momentum;
            Cuda::Buffer<Node> Nodes;
            Cuda::Buffer<int> Heads, Next;
            std::vector<PhaseChangeParticle2D> Readback;

        public:
            bool Step(const PhaseChangeSettings2D& settings, PhaseChangePhase2D phase, float dt,
                      std::vector<PhaseChangeParticle2D>& particles, std::string& error) override
            {
                try
                {
                    ValidatePhaseChangeParticles2D(particles, settings);
                    if (particles.empty())
                    {
                        error.clear();
                        return true;
                    }
                    Cuda::Check(cudaSetDevice(GetCudaBackendInfo().DeviceIndex));
                    Queue.Initialize();
                    const int count = static_cast<int>(particles.size());
                    const int width = static_cast<int>(std::ceil((settings.BoundsMaximum.X - settings.BoundsMinimum.X) / settings.CellSize)) + 1;
                    const int height = static_cast<int>(std::ceil((settings.BoundsMaximum.Y - settings.BoundsMinimum.Y) / settings.CellSize)) + 1;
                    const int cells = width * height;
                    Particles.Reserve(count);
                    Momentum.Reserve(count);
                    Next.Reserve(count);
                    Nodes.Reserve(cells);
                    Heads.Reserve(cells);
                    Readback.resize(count);
                    Cuda::Check(cudaMemcpyAsync(Particles.Data, particles.data(), count * sizeof(PhaseChangeParticle2D), cudaMemcpyHostToDevice, Queue.Handle));
                    Cuda::Check(cudaMemsetAsync(Heads.Data, 0xff, cells * sizeof(int), Queue.Handle));
                    Prepare<<<Cuda::Blocks(count), 256, 0, Queue.Handle>>>(Particles.Data, Momentum.Data, Heads.Data, Next.Data, count, width, dt, settings);
                    Cuda::Check(cudaGetLastError());
                    Order<<<Cuda::Blocks(cells), 256, 0, Queue.Handle>>>(Heads.Data, Next.Data, cells);
                    Cuda::Check(cudaGetLastError());
                    TransferGrid<<<Cuda::Blocks(cells), 256, 0, Queue.Handle>>>(Particles.Data, Momentum.Data, Heads.Data, Next.Data, Nodes.Data, width, height, dt, settings);
                    Cuda::Check(cudaGetLastError());
                    HeatGrid<<<Cuda::Blocks(cells), 256, 0, Queue.Handle>>>(Nodes.Data, width, height, dt, phase, settings);
                    Cuda::Check(cudaGetLastError());
                    TransferParticles<<<Cuda::Blocks(count), 256, 0, Queue.Handle>>>(Particles.Data, Nodes.Data, count, width, dt, settings);
                    Cuda::Check(cudaGetLastError());
                    Cuda::Check(cudaMemcpyAsync(Readback.data(), Particles.Data, count * sizeof(PhaseChangeParticle2D), cudaMemcpyDeviceToHost, Queue.Handle));
                    Cuda::Check(cudaStreamSynchronize(Queue.Handle));
                    ValidatePhaseChangeParticles2D(Readback, settings);
                    particles.swap(Readback);
                    error.clear();
                    return true;
                }
                catch (const std::exception& exception)
                {
                    if (Queue.Handle)
                    {
                        cudaStreamSynchronize(Queue.Handle);
                    }
                    error = exception.what();
                    return false;
                }
            }
        };
    }

    std::unique_ptr<PhaseChangeGpuSolver2D> CreateCudaPhaseChangeSolver2D()
    {
        return std::make_unique<CudaPhaseChangeSolver2D>();
    }
}
