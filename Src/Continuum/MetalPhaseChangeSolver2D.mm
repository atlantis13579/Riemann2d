#if defined(RIEMANN2D_HAS_METAL)
#include "Continuum/PhaseChangeGpuSolver2D.h"
#include "Core/MetalCompute.h"

#include <stdexcept>

namespace Riemann2D
{
    namespace
    {
        using namespace MetalCompute;
        const char *PhaseChangeShaders =
#include "PhaseChangeMetalKernels2D.h"
            ;
        class MetalPhaseChangeSolver2D final : public PhaseChangeGpuSolver2D
        {
            std::unique_ptr<MetalDevice> Queue;
            SharedBuffer Particles, Grid, Heads, Next, Stress;
            SharedProgram Clear, Prepare, Order, TransferGrid, Heat, TransferParticles;
            std::vector<PhaseChangeParticle2D> Readback;

          public:
            bool Step(const PhaseChangeSettings2D &settings, PhaseChangePhase2D phase, float dt,
                      std::vector<PhaseChangeParticle2D> &particles, std::string &error) override
            {
                try
                {
                    ValidatePhaseChangeParticles2D(particles, settings);
                    if (!Queue)
                    {
                        Queue = CreateMetalDevice();
                        if (!Queue)
                        {
                            throw std::runtime_error("Native compute support was not built");
                        }
                        Clear = Queue->CreateProgram(PhaseChangeShaders, "PhaseClear");
                        Prepare = Queue->CreateProgram(PhaseChangeShaders, "PhasePrepare");
                        Order = Queue->CreateProgram(PhaseChangeShaders, "PhaseOrder");
                        Heat = Queue->CreateProgram(PhaseChangeShaders, "PhaseHeat");
                        TransferGrid = Queue->CreateProgram(PhaseChangeShaders, "PhaseGrid");
                        TransferParticles = Queue->CreateProgram(PhaseChangeShaders, "PhaseParticles");
                    }
                    if (particles.empty())
                    {
                        error.clear();
                        return true;
                    }
                    const int count = static_cast<int>(particles.size());
                    const int width = static_cast<int>(std::ceil((settings.BoundsMaximum.X - settings.BoundsMinimum.X) /
                                                                 settings.CellSize)) +
                                      1;
                    const int height = static_cast<int>(std::ceil(
                                           (settings.BoundsMaximum.Y - settings.BoundsMinimum.Y) / settings.CellSize)) +
                                       1;
                    const int cells = width * height;
                    Constants p;
                    FillPhaseChangeConstants2D(p, settings, phase, dt, count, width, height);
                    ReserveMetalBuffer(*Queue, Particles, count * sizeof(PhaseChangeParticle2D));
                    ReserveMetalBuffer(*Queue, Grid, cells * 5 * sizeof(float));
                    ReserveMetalBuffer(*Queue, Heads, cells * sizeof(int));
                    ReserveMetalBuffer(*Queue, Next, count * sizeof(int));
                    ReserveMetalBuffer(*Queue, Stress, count * 4 * sizeof(float));
                    Readback.resize(count);
                    Queue->Upload(Particles, particles.data(), count * sizeof(PhaseChangeParticle2D));
                    const Bindings bindings{Particles, Grid, Heads, Next, Stress};
                    Queue->Dispatch(Clear, bindings, p, cells);
                    Queue->Dispatch(Prepare, bindings, p, count);
                    Queue->Dispatch(Order, bindings, p, cells);
                    Queue->Dispatch(TransferGrid, bindings, p, cells);
                    Queue->Dispatch(Heat, bindings, p, cells);
                    Queue->Dispatch(TransferParticles, bindings, p, count);
                    Queue->Download({{Particles, Readback.data(), count * sizeof(PhaseChangeParticle2D)}});
                    ValidatePhaseChangeParticles2D(Readback, settings);
                    particles.swap(Readback);
                    error.clear();
                    return true;
                }
                catch (const std::exception &exception)
                {
                    if (Queue)
                    {
                        Queue->Finish();
                    }
                    Queue.reset();
                    Particles.reset();
                    Grid.reset();
                    Heads.reset();
                    Next.reset();
                    Stress.reset();
                    error = exception.what();
                    return false;
                }
            }
        };
    } // namespace

    std::unique_ptr<PhaseChangeGpuSolver2D> CreateMetalPhaseChangeSolver2D()
    {
        return std::make_unique<MetalPhaseChangeSolver2D>();
    }
} // namespace Riemann2D

#endif
