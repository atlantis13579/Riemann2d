#include "Test.h"
#include "Fluid/FluidSimulation2D.h"

#include <cmath>
#include <set>
#include <vector>

using namespace Riemann2D;

R2_TEST("Fluid spatial grid matches brute force across negative cells and hash collisions")
{
    std::vector<FluidParticle2D> particles;
    for (int i = 0; i < 1200; ++i)
    {
        particles.push_back({{std::sin(static_cast<float>(i) * 1.7f) * 12.0f,
                              std::cos(static_cast<float>(i) * 0.7f) * 12.0f}});
    }
    ParticleGrid2D grid;
    grid.Build(particles, 0.37f);
    for (std::size_t i = 0; i < particles.size(); i += 13)
    {
        std::set<std::size_t> expected;
        std::set<std::size_t> actual;
        constexpr float radius = 0.81f;
        for (std::size_t j = 0; j < particles.size(); ++j)
        {
            if ((particles[j].Position - particles[i].Position).SquareLength() < radius * radius)
            {
                expected.insert(j);
            }
        }
        grid.Query(particles[i].Position, radius, [&](std::size_t j) {
            if ((particles[j].Position - particles[i].Position).SquareLength() < radius * radius)
            {
                R2_REQUIRE(actual.insert(j).second);
            }
        });
        R2_REQUIRE(expected == actual);
    }
}

R2_TEST("Fluid sampling reports occupancy and local velocity")
{
    FluidSimulation2D fluid;
    fluid.CreateBlock({-1.0f, -1.0f}, {1.0f, 1.0f}, 0.3f);

    R2_REQUIRE(fluid.SampleOccupancy(Vector2::Zero()) > 0.9f);
    R2_REQUIRE(NearlyEqual(fluid.SampleOccupancy({5.0f, 5.0f}), 0.0f));
    R2_REQUIRE(fluid.SampleVelocity(Vector2::Zero()).SquareLength() <= Epsilon);
}
