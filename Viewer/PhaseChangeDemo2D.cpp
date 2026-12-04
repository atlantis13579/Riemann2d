#include "PhaseChangeDemo2D.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace Riemann2D::Viewer
{
    std::unique_ptr<PhaseChangeSimulation2D> CreatePhaseChangeBoxDemo2D(float cellSize)
    {
        PhaseChangeSettings2D settings;
        settings.CellSize = cellSize;
        settings.BoundsMaximum.X = PhaseChangeWallX2D + 1.5f * cellSize - 0.01f;
        settings.HeatingRate = 1.2f;
        settings.RightWallHeatingRate = 2.0f;
        settings.RightWallHeight = PhaseChangeWallHeight2D;
        settings.CoolingRate = 1.65f;
        settings.CoolingLiquidFraction = 0.94f;
        settings.FloorFriction = 120.0f;
        settings.GroundGripDepth = 0.08f;
        settings.Material.Viscosity = 0.35f;
        settings.InelasticGroundContact = true;
        const Vector2 ramp = PhaseChangeSlideEnd2D - PhaseChangeSlideTop2D;
        const float angle = std::atan2(ramp.Y, ramp.X);
        settings.SlideDirection = {std::cos(angle), std::sin(angle)};
        const float startX = -1.40f;
        const float exitX = PhaseChangeSlideEnd2D.X + 0.07f;
        settings.SlideDistance = (exitX - startX) / settings.SlideDirection.X;
        std::unique_ptr<PhaseChangeSimulation2D> simulation = std::make_unique<PhaseChangeSimulation2D>(settings);
        const float spacing = cellSize * 0.625f;
        const int count = static_cast<int>(std::round(1.0f / spacing));
        const float halfExtent = 0.5f * (count - 1) * spacing;
        const float rampHeight = PhaseChangeSlideTop2D.Y +
            (startX - PhaseChangeSlideTop2D.X) * ramp.Y / ramp.X;
        const Vector2 center{startX, rampHeight + halfExtent / settings.SlideDirection.X + 0.015f};
        std::vector<Vector2> positions;
        std::vector<float> enthalpies;
        for (int y = 0; y < count; ++y)
        {
            for (int x = 0; x < count; ++x)
            {
                const Vector2 local{(x + 0.5f - 0.5f * count) * spacing, (y + 0.5f - 0.5f * count) * spacing};
                positions.push_back(center + local.Rotated(angle));
                // Prewarm the lower edge so the upper corner survives the melt.
                enthalpies.push_back(0.18f + 0.22f * (0.5f + local.X));
            }
        }
        if (!simulation->Initialize(positions, enthalpies, PhaseChangePhase2D::Sliding))
        {
            throw std::runtime_error("Unable to initialize phase-change box");
        }
        return simulation;
    }

    namespace
    {
        struct SurfacePoint
        {
            Vector2 Position;
            float Density = 0;
        };

        void AddSurfaceTriangle(Render::DrawPacket& draw, const std::array<SurfacePoint, 3>& triangle)
        {
            constexpr float threshold = 0.42f;
            std::array<SurfacePoint, 4> polygon;
            int count = 0;
            for (int i = 0; i < 3; ++i)
            {
                const SurfacePoint& a = triangle[i];
                const SurfacePoint& b = triangle[(i + 1) % 3];
                if (a.Density >= threshold)
                {
                    polygon[count++] = a;
                }
                if ((a.Density >= threshold) != (b.Density >= threshold))
                {
                    const float t = (threshold - a.Density) / (b.Density - a.Density);
                    polygon[count++] = {Vector2::Lerp(a.Position, b.Position, t), threshold};
                }
            }
            if (count < 3)
            {
                return;
            }
            const std::uint32_t base = static_cast<std::uint32_t>(draw.Vertices.size());
            for (int i = 0; i < count; ++i)
            {
                const Render::Color color{0.30f, 0.72f, 0.94f, 1};
                draw.Vertices.push_back({polygon[i].Position, color, {}});
            }
            for (int i = 1; i + 1 < count; ++i)
            {
                draw.Indices.insert(draw.Indices.end(), {base, base + i, base + i + 1});
            }
        }
    }

    Render::DrawPacket BuildPhaseChangeDraw2D(const PhaseChangeSimulation2D& simulation)
    {
        Render::DrawPacket draw;
        draw.DebugName = "Blue phase-change box surface";
        const std::vector<PhaseChangeParticle2D>& particles = simulation.GetParticles();
        if (particles.empty())
        {
            return draw;
        }
        const PhaseChangeSettings2D& settings = simulation.GetSettings();
        Vector2 minimum = particles.front().Position, maximum = minimum;
        for (const PhaseChangeParticle2D& particle : particles)
        {
            minimum = minimum.Min(particle.Position);
            maximum = maximum.Max(particle.Position);
        }
        const float cell = settings.CellSize * 0.35f;
        const float radius = 1.2f * settings.CellSize;
        minimum = {std::floor((minimum.X - 2 * radius) / cell) * cell,
                   std::floor((minimum.Y - 2 * radius) / cell) * cell};
        maximum += 2 * radius;
        const int width = static_cast<int>(std::ceil((maximum.X - minimum.X) / cell)) + 1;
        const int height = static_cast<int>(std::ceil((maximum.Y - minimum.Y) / cell)) + 1;
        std::vector<SurfacePoint> field(static_cast<std::size_t>(width) * height);
        for (int y = 0; y < height; ++y)
        {
            for (int x = 0; x < width; ++x)
            {
                field[x + y * width].Position = minimum + Vector2(x * cell, y * cell);
            }
        }
        const float normalization = 3 * 0.625f * 0.625f / (1.2f * 1.2f * Pi);
        for (const PhaseChangeParticle2D& particle : particles)
        {
            const Vector2 local = particle.Position - minimum;
            const int x0 = std::max(0, static_cast<int>((local.X - radius) / cell));
            const int y0 = std::max(0, static_cast<int>((local.Y - radius) / cell));
            const int x1 = std::min(width - 1, static_cast<int>((local.X + radius) / cell));
            const int y1 = std::min(height - 1, static_cast<int>((local.Y + radius) / cell));
            for (int y = y0; y <= y1; ++y)
            {
                for (int x = x0; x <= x1; ++x)
                {
                    SurfacePoint& sample = field[x + y * width];
                    const float q = std::max(0.0f, 1 - (sample.Position - particle.Position).SquareLength() / (radius * radius));
                    const float weight = normalization * q * q;
                    sample.Density += weight;
                }
            }
        }
        for (SurfacePoint& sample : field)
        {
            sample.Position.Y = std::max(sample.Position.Y, settings.Ground);
        }
        for (int y = 0; y + 1 < height; ++y)
        {
            for (int x = 0; x + 1 < width; ++x)
            {
                const int index = x + y * width;
                AddSurfaceTriangle(draw, {field[index], field[index + 1], field[index + width + 1]});
                AddSurfaceTriangle(draw, {field[index], field[index + width + 1], field[index + width]});
            }
        }
        return draw;
    }
}
